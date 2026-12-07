"""
train_qlora.py — LoRA/QLoRA training for Qwen2.5-VL on ViVQA / ViTextVQA.

HARD CONSTRAINT OF THE PROJECT: PEFT only, NO full fine-tuning.
The base weights are frozen (and quantised to 4-bit NF4); only the LoRA adapter is trained.
Evidence of compliance is printed and written to train_log.json: trainable parameters / total.

This script does NOT load the model itself — it reuses `src.models.vlm_loader.load_vlm_for_training`
so that every choice (quantisation, dtype, target_modules) lives in ONE place: configs/*.yaml.

Three things this script does that exist nowhere else in the repo:
  1. Builds training samples: (image + question) -> a prompt IDENTICAL to the eval prompt, plus the gold answer.
     The training prompt must match the eval prompt, otherwise there is a distribution shift.
  2. LABEL MASKING: the loss is computed only on the ANSWER part. Without masking the model
     learns to regenerate the question and the image -> the loss drops nicely but answer quality does not improve.
  3. Measures the real cost: seconds/step and peak VRAM -> evidence for fixing `max_pixels` (W7).

How to run (Colab, GPU):
  # 30-step smoke run at 512-token resolution
  !python -u -m src.adaptation.train_qlora --dataset vivqa \
      --run_name W06_smoke_qlora_qwen25vl_vivqa_mp512_seed42 \
      --limit 200 --max_steps 30 --max_pixels 401408

  # the same at 1280 tokens -> cost comparison
  !python -u -m src.adaptation.train_qlora --dataset vivqa \
      --run_name W06_smoke_qlora_qwen25vl_vivqa_mp1280_seed42 \
      --limit 200 --max_steps 30 --max_pixels 1003520

  # W08: QLoRA + OCR-enhanced prompting (B3) on the fixed subset; B2-sub = the same command without --mode/--ocr_*
  !python -u -m src.adaptation.train_qlora --dataset vitextvqa_official \
      --data_file <drive>/data/vitextvqa_official/train_subset8000_byimage_seed42.json \
      --run_name W08_B3_qlora_ocr_... --epochs 1 --mode ocr --ocr_backend paddleocr

  # W09: repeat B2-sub / B3 with another training seed (the training subset KEEPS seed 42)
  !python -u -m src.adaptation.train_qlora ... --seed 43

  # W10: LoRA configuration ablation on the B3 recipe (H3: placement, H4: rank)
  !python -u -m src.adaptation.train_qlora ... --lora_targets all_linear_llm --lora_r 4   # A2, same budget
  !python -u -m src.adaptation.train_qlora ... --lora_r 64                                # A3, alpha = 128

  # W11: SHARED adapter — train on a mix of datasets (replace --dataset/--data_file with --mix, repeatable)
  !python -u -m src.adaptation.train_qlora --run_name W11_SH_qlora_... --epochs 1 \
      --mix vivqa=data/vivqa/train.json \
      --mix vitextvqa_official=data/vitextvqa_official/train_subset8000_byimage_seed42.json \
      --mode ocr --ocr_backend paddledet_vietocr
  (each dataset uses its own default OCR cache; the OCR settings must be identical, otherwise -> stop)

Resume after a Colab disconnect: re-run EXACTLY the same command (same --run_name) -> resumes automatically.

Offline test (no GPU, no network, no torch needed):
  python -m src.adaptation.train_qlora --selftest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/ViVQA-VLM"

# Training file of each dataset (path relative to drive_root).
DATASETS = {
    "vivqa": {"train_rel": "data/vivqa/train.json"},
    "vitextvqa_official": {"train_rel": "data/vitextvqa_official/train.json"},
}
OCR_MODES = {"ocr", "ocr_rag"}   # matches src.prompting.builder.OCR_MODES (keeps this module importable without dependencies)

IGNORE_INDEX = -100          # PyTorch convention: positions labelled -100 are IGNORED when computing the loss
QWEN_TURN_END = "<|im_end|>"  # Qwen2.5 end-of-turn token; required so the model knows when to stop


# --------------------------------------------------------------------------- #
# Shared utilities (keep in sync with src/eval/run_baseline.py)
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    print(msg, flush=True)


def _write_json(path: str, obj: Any, indent: Optional[int] = 2) -> None:
    """Write .tmp then rename -> never leaves a half-written file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# 1) LABEL MASKING — pure Python function, kept separate so it can be tested WITHOUT a GPU
# --------------------------------------------------------------------------- #
def build_labels(input_id_rows: List[List[int]], prompt_lens: List[int],
                 attention_rows: List[List[int]]) -> List[List[int]]:
    """
    Build the labels for the loss: keep only the ANSWER part, mask the prompt and the padding.

    Why: a generative model learns by predicting the next token over the WHOLE sequence.
    Without masking it spends most of its capacity regenerating the question and the image tokens —
    the loss looks good but answers do not get better.

    Assumption: RIGHT padding (padding_side='right'), so the prompt is always at the
    start of the sequence: positions [0, prompt_len) are the prompt, then the answer, then padding.

    Args:
        input_id_rows:  input_ids of each sample (padded) as lists of integers.
        prompt_lens:    number of tokens of the prompt part only (image tokens included) per sample.
        attention_rows: the matching attention_mask (1 = real token, 0 = padding).

    Returns:
        A list of labels of the same size; ignored positions hold IGNORE_INDEX.
    """
    if not (len(input_id_rows) == len(prompt_lens) == len(attention_rows)):
        raise ValueError("input_ids, prompt_lens, attention_mask must have the same number of samples")

    labels: List[List[int]] = []
    for ids, p_len, attn in zip(input_id_rows, prompt_lens, attention_rows):
        if len(ids) != len(attn):
            raise ValueError("input_ids and attention_mask must have the same length")
        if p_len > len(ids):
            raise ValueError(f"prompt_len ({p_len}) is longer than the whole sequence ({len(ids)})")
        row = [
            IGNORE_INDEX if (i < p_len or attn[i] == 0) else ids[i]
            for i in range(len(ids))
        ]
        if all(v == IGNORE_INDEX for v in row):
            raise ValueError("A sample is fully masked -> nothing left to learn (empty answer?)")
        labels.append(row)
    return labels


# --------------------------------------------------------------------------- #
# 2) Build the training text — also pure Python, testable offline
# --------------------------------------------------------------------------- #
def build_target_text(answer: str, turn_end: str = QWEN_TURN_END) -> str:
    """
    The part the model must generate: the answer + the end-of-turn token.

    Without the end-of-turn token the model cannot learn WHEN TO STOP — exactly the
    'rambling answer' error seen in the W5 baseline.
    """
    answer = " ".join(str(answer).split())          # tidy whitespace, keep Vietnamese diacritics
    if not answer:
        raise ValueError("Empty answer — this sample must be dropped before it enters a batch")
    return answer + turn_end


def plan_schedule(n_samples: int, batch_size: int, grad_accum: int, epochs: float,
                  warmup_ratio: float, max_steps: Optional[int] = None) -> Dict[str, int]:
    """
    Convert the training schedule into a NUMBER OF STEPS.

    Why: `TrainingArguments` in transformers 5.x only accepts `warmup_steps`,
    not `warmup_ratio`. The project config is stated as a RATIO (more sensible
    because it does not depend on dataset size), so it is converted here — in one single place.

    Returns: {"steps_per_epoch", "total_steps", "warmup_steps"}.
    """
    import math
    eff_batch = max(int(batch_size) * int(grad_accum), 1)
    steps_per_epoch = max(1, math.ceil(max(int(n_samples), 1) / eff_batch))
    total_steps = int(max_steps) if max_steps else max(1, int(round(steps_per_epoch * float(epochs))))
    ratio = float(warmup_ratio or 0.0)
    warmup_steps = max(1, int(round(ratio * total_steps))) if ratio > 0 else 0
    return {"steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "warmup_steps": warmup_steps}


def pick_answer(sample: Dict[str, Any]) -> str:
    """
    ViVQA has 1 answer per question; ViTextVQA may have several. Convention: take the FIRST answer.
    Recorded in the log for reproducibility; a change of convention must be made here, in one single place.
    """
    answers = sample.get("answers") or []
    if not answers:
        raise ValueError(f"Sample {sample.get('question_id')} has no answer")
    return str(answers[0])


def filter_trainable(samples: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Drop samples that cannot be trained on (empty answer, missing image). Returns (kept_samples, dropped_ids)."""
    keep, dropped = [], []
    for s in samples:
        answers = [a for a in (s.get("answers") or []) if str(a).strip()]
        if not answers:
            dropped.append(str(s.get("question_id")))
            continue
        if not os.path.exists(s["image_path"]):
            dropped.append(str(s.get("question_id")))
            continue
        keep.append(s)
    return keep, dropped


MAX_DROP_FRAC = 0.01   # dropping > 1% of samples = almost certainly missing images (incomplete copy), not bad data


def check_drop_ratio(n_keep: int, n_drop: int, image_dir: str = "", max_frac: float = MAX_DROP_FRAC) -> None:
    """Stop outright if too many samples are dropped: silently training on incomplete data would bias the results."""
    total = n_keep + n_drop
    if total and n_drop / total > max_frac:
        raise ValueError(f"Dropped {n_drop}/{total} samples (> {max_frac:.0%}) — almost certainly missing images in "
                         f"{image_dir or 'the image folder'}. Run again (missing images will be copied) or check the data.")


# --------------------------------------------------------------------------- #
# 3) Config
# --------------------------------------------------------------------------- #
def load_config(path: str, max_pixels: Optional[int] = None, dtype: Optional[str] = None,
                mode: Optional[str] = None, batch_size: Optional[int] = None,
                grad_accum: Optional[int] = None,
                grad_checkpointing: Optional[bool] = None,
                epochs: Optional[float] = None,
                seed: Optional[int] = None,
                lora_r: Optional[int] = None,
                lora_alpha: Optional[int] = None,
                lora_targets: Optional[str] = None) -> Dict[str, Any]:
    """Read the config + allow overriding a few parameters via the CLI (for ablations, without editing the original file)."""
    import yaml
    with open(path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    if max_pixels is not None:
        cfg["model"]["max_pixels"] = int(max_pixels)
    if dtype is not None:
        cfg["model"]["torch_dtype"] = dtype
        cfg.setdefault("quantization", {})["bnb_4bit_compute_dtype"] = dtype
    if mode is not None:
        cfg["prompting"]["mode"] = mode
    # Three SPEED knobs: they matter when VRAM is left over but the GPU is not fully used.
    if batch_size is not None:
        cfg["training"]["per_device_batch_size"] = int(batch_size)
    if grad_accum is not None:
        cfg["training"]["gradient_accumulation_steps"] = int(grad_accum)
    if grad_checkpointing is not None:
        cfg["training"]["gradient_checkpointing"] = bool(grad_checkpointing)
    # The number of epochs determines the WHOLE learning-rate schedule (warmup + decay spread over all steps),
    # so 1 epoch of a 3-epoch schedule DIFFERS from a 1-epoch run -> overridden here, part of the signature.
    if epochs is not None:
        cfg["training"]["epochs"] = float(epochs)
    # W09: training seed (LoRA initialisation, batch order, dropout) to measure seed stability.
    # cfg["run"]["seed"] is part of the run signature -> different seed = different run (no wrong resume).
    # None -> keep the config file seed (42): signatures of old runs do NOT change.
    if seed is not None:
        cfg["run"]["seed"] = int(seed)
    # W10: LoRA configuration ablation (H3: placement, H4: rank). All three keys live in cfg["lora"]
    # -> part of the run signature. None -> keep the config file: signatures of W07–W09 runs do NOT change.
    # Changing r without passing alpha -> alpha = 2·r (keeps the scale alpha/r = 2 as in the original r16/α32 configuration),
    # so that the rank comparison is not confounded with a change in update step size.
    if lora_targets is not None:
        from src.adaptation.lora_targets import preset_target_modules
        cfg["lora"]["target_modules"] = preset_target_modules(lora_targets)
    if lora_r is not None:
        cfg["lora"]["r"] = int(lora_r)
        if lora_alpha is None:
            cfg["lora"]["lora_alpha"] = 2 * int(lora_r)
    if lora_alpha is not None:
        cfg["lora"]["lora_alpha"] = int(lora_alpha)
    return cfg


# --------------------------------------------------------------------------- #
# 3b) Safe resume — pure Python, testable without a GPU
# --------------------------------------------------------------------------- #
CKPT_PREFIX = "checkpoint-"
SIGNATURE_FILE = "run_signature.json"
# The key only affects HOW results are stored, not the computation -> not part of the signature
_SIG_EXCLUDE_TRAINING = ("save_strategy", "save_steps", "save_total_limit", "logging_steps")


def find_resume_checkpoint(ckpt_dir: str) -> Optional[str]:
    """Latest COMPLETE checkpoint (checkpoint-N with trainer_state.json), or None."""
    if not os.path.isdir(ckpt_dir):
        return None
    best, best_step = None, -1
    for name in os.listdir(ckpt_dir):
        if not name.startswith(CKPT_PREFIX):
            continue
        try:
            step = int(name[len(CKPT_PREFIX):])
        except ValueError:
            continue
        path = os.path.join(ckpt_dir, name)
        # A checkpoint being written when Colab disconnects lacks trainer_state.json -> skip it
        if os.path.isfile(os.path.join(path, "trainer_state.json")) and step > best_step:
            best, best_step = path, step
    return best


def session_losses(hf_train_loss: float, global_step: int, session_steps: int,
                   log_history: List[Dict[str, Any]]) -> Dict[str, float]:
    """Loss that is reported correctly even when continuing from a checkpoint.

    transformers 5.x computes train_loss = (sum of the losses of the steps IN THIS SESSION) / global_step,
    but global_step also includes the steps run before resuming -> the loss is pulled down
    (e.g. 7 steps/12 -> ~42% too low). Correction: multiply back by global_step / session_steps.
    Without resume session_steps == global_step -> the old value is kept.
    """
    nan = float("nan")
    mean = (float(hf_train_loss) * global_step / session_steps) if session_steps else nan
    logged = [float(h["loss"]) for h in (log_history or []) if "loss" in h]
    return {"final_loss": round(mean, 4),
            "last_logged_loss": round(logged[-1], 4) if logged else nan,
            "hf_train_loss_raw": round(float(hf_train_loss), 4)}


def run_signature(cfg: Dict[str, Any], data_sha256: str, n_samples: int,
                  limit: Optional[int], max_steps: Optional[int]) -> Dict[str, Any]:
    """Fingerprint of ONE run: everything that affects the computation. Different signature = different run."""
    c = copy.deepcopy(cfg)
    c.get("run", {}).pop("name", None)
    for k in _SIG_EXCLUDE_TRAINING:
        c.get("training", {}).pop(k, None)
    payload = {"cfg": c, "data_sha256": data_sha256, "n_samples": n_samples,
               "limit": limit, "max_steps": max_steps}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {"sha256": digest, **payload}


def check_or_write_signature(out_dir: str, sig: Dict[str, Any]) -> bool:
    """
    First time: write the signature. Later (resume): the signature MUST match, otherwise raise an error —
    prevents appending checkpoints of an old configuration/data to a new run (mixed results).
    Returns True if the signature already exists and matches.
    """
    path = os.path.join(out_dir, SIGNATURE_FILE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fp:
            old = json.load(fp)
        if old.get("sha256") != sig["sha256"]:
            raise ValueError(f"{path} differs from the current configuration/data -> use a new run_name "
                             f"(or delete the old run folder if you really want to retrain from scratch)")
        return True
    _write_json(path, sig)
    return False


def attach_ocr_for_training(cfg: Dict[str, Any], samples: List[Dict[str, Any]], drive_root: str, dataset: str,
                            ocr_backend: Optional[str], ocr_cache: Optional[str], ocr_template: Optional[str],
                            ocr_max_chars: Optional[int], ocr_min_conf: Optional[float]) -> Optional[Dict[str, Any]]:
    """
    W08: OCR mode -> attach OCR to the samples + write the settings to cfg["prompting"]["ocr"] (part of the run signature).
    Must be called BEFORE run_signature. Not an OCR mode -> cfg unchanged (old run signatures do not change).
    """
    from src.data.ocr import OCR_DEFAULTS, default_cache_path, setup_ocr_prompting
    use_ocr = cfg["prompting"]["mode"] in OCR_MODES
    extra = [ocr_template, ocr_max_chars, ocr_min_conf]
    if (ocr_backend or ocr_cache or any(v is not None for v in extra)) and not use_ocr:
        raise ValueError("--ocr_* can only be used with --mode ocr")
    if not use_ocr:
        return None
    if not (ocr_backend or ocr_cache):
        raise ValueError("--mode ocr requires --ocr_backend (e.g. paddleocr) or --ocr_cache")
    path = ocr_cache or default_cache_path(drive_root, dataset, ocr_backend)
    return setup_ocr_prompting(
        cfg, samples, path,
        template=ocr_template if ocr_template is not None else OCR_DEFAULTS["template"],
        max_chars=ocr_max_chars if ocr_max_chars is not None else OCR_DEFAULTS["max_chars"],
        min_conf=ocr_min_conf if ocr_min_conf is not None else OCR_DEFAULTS["min_conf"])


# --------------------------------------------------------------------------- #
# 3c) W11 — train on a MIX of datasets (shared adapter). Pure Python, testable offline.
# --------------------------------------------------------------------------- #
# OCR settings must be IDENTICAL across datasets (same engine, same template/threshold) — only the image subset differs.
MIX_COMMON_OCR_KEYS = ("backend", "cache_format", "engine", "cache_file", "template", "max_chars", "min_conf")
MIX_ORDER_NOTE = "ghép các phần theo thứ tự --mix, xáo bằng random.Random(seed), rồi RandomSampler(seed) của Trainer"


def parse_mix(items: Optional[List[str]]) -> List[Tuple[str, str]]:
    """['vivqa=data/vivqa/train.json', ...] -> [('vivqa', 'data/vivqa/train.json'), ...]. Needs >= 2 different datasets."""
    parts: List[Tuple[str, str]] = []
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--mix '{it}' is malformed, DATASET=FILE expected (e.g. vivqa=data/vivqa/train.json)")
        ds, path = (x.strip() for x in it.split("=", 1))
        if ds not in DATASETS:
            raise ValueError(f"--mix: dataset '{ds}' is invalid (available: {list(DATASETS)})")
        if not path:
            raise ValueError(f"--mix: missing file for {ds}")
        parts.append((ds, path))
    if len(parts) < 2:
        raise ValueError("--mix requires at least 2 parts (2 datasets)")
    if len({d for d, _ in parts}) != len(parts):
        raise ValueError("--mix: each dataset may appear only once")
    return parts


def merge_ocr_settings(by_ds: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Merge each part's cfg['prompting']['ocr'] into ONE entry (into the run signature). Different settings -> error."""
    first_ds, first = next(iter(by_ds.items()))
    for ds, o in by_ds.items():
        diff = {k: (first.get(k), o.get(k)) for k in MIX_COMMON_OCR_KEYS if first.get(k) != o.get(k)}
        if diff:
            raise ValueError(f"OCR of '{ds}' differs from '{first_ds}' in {diff} -> all datasets must use the SAME OCR engine "
                             f"and settings (shared adapter = one prompt rule for every question)")
    merged = {k: copy.deepcopy(first.get(k)) for k in MIX_COMMON_OCR_KEYS}
    merged["subset_sha256_by_dataset"] = {ds: o["subset_sha256"] for ds, o in by_ds.items()}
    return merged


def mixed_data_sha(parts: List[Tuple[str, str]]) -> str:
    """Data fingerprint of a mixed run: sha256 of [(dataset, file sha256), ...] in --mix order."""
    return hashlib.sha256(json.dumps([list(p) for p in parts], ensure_ascii=False).encode("utf-8")).hexdigest()


def shuffle_mixed(samples: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """Shuffle the datasets together evenly (reproducible). The Trainer shuffles again -> this is a second safeguard."""
    import random
    out = list(samples)
    random.Random(seed).shuffle(out)
    return out


def prepare_mixed(cfg: Dict[str, Any], mix: List[Tuple[str, str]], drive_root: str, limit: Optional[int],
                  ocr_backend: Optional[str], ocr_template: Optional[str], ocr_max_chars: Optional[int],
                  ocr_min_conf: Optional[float], image_dirs: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Load + filter + attach OCR for EACH part like a single run (same functions, same sample-drop threshold), then merge + shuffle.
    Writes cfg['prompting']['ocr'] (merged) BEFORE the run signature is computed. image_dirs: only used in offline tests.
    """
    from src.data.vivqa_dataset import load_vivqa
    samples: List[Dict[str, Any]] = []
    dropped: List[str] = []
    parts_meta: List[Dict[str, Any]] = []
    ocr_by_ds: Dict[str, Dict[str, Any]] = {}
    stats_by_ds: Dict[str, Dict[str, Any]] = {}
    for ds, rel in mix:
        f = rel if os.path.isabs(rel) else os.path.join(drive_root, rel)
        if image_dirs is not None:
            idir = image_dirs[ds]
        else:
            from src.eval.run_baseline import prepare_images
            idir = prepare_images(ds, drive_root)
        part = load_vivqa(f, image_dir=idir, max_samples=limit)
        part, drop = filter_trainable(part)
        if not part:
            raise ValueError(f"{ds}: no trainable samples left after filtering")
        check_drop_ratio(len(part), len(drop), idir)
        for s in part:
            s["source_dataset"] = ds
        st = attach_ocr_for_training(cfg, part, drive_root, ds, ocr_backend, None,
                                     ocr_template, ocr_max_chars, ocr_min_conf)
        if st:
            ocr_by_ds[ds] = copy.deepcopy(cfg["prompting"]["ocr"])
            stats_by_ds[ds] = st
        parts_meta.append({"dataset": ds,
                           "data_file": os.path.relpath(f, drive_root) if f.startswith(drive_root) else f,
                           "data_file_sha256": _sha256(f), "num_samples": len(part), "num_dropped": len(drop)})
        samples += part
        dropped += drop
    if ocr_by_ds:
        cfg["prompting"]["ocr"] = merge_ocr_settings(ocr_by_ds)
    seed = int(cfg["run"]["seed"])
    return {"samples": shuffle_mixed(samples, seed), "dropped": dropped, "parts": parts_meta,
            "ocr_stats": stats_by_ds or None,
            "data_sha": mixed_data_sha([(p["dataset"], p["data_file_sha256"]) for p in parts_meta])}


# --------------------------------------------------------------------------- #
# 4) Dataset + Collator (need torch/transformers -> imported lazily inside)
# --------------------------------------------------------------------------- #
def make_collate_fn(processor, cfg: Dict[str, Any]):
    """
    Return the function that collates several samples into one batch in the Qwen2.5-VL format.

    For a VLM this is where things most often go wrong, because the prompt length DEPENDS ON THE IMAGE: each image expands into
    a different number of tokens depending on its resolution. So prompt_len must be measured by letting the
    processor handle the prompt part + exactly that image on its own, not guessed from the text length.
    """
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from src.prompting.builder import prompt_for_sample, to_chat_messages

    prompting = cfg["prompting"]
    # RIGHT padding: build_labels assumes the prompt is at the start of the sequence.
    processor.tokenizer.padding_side = "right"

    def collate(batch: List[Dict[str, Any]]):
        texts, prompt_texts, images_per_sample = [], [], []
        for s in batch:
            image = Image.open(s["image_path"]).convert("RGB")
            # Same prompt builder as at eval time (run_eval) -> no train/eval prompt mismatch (including the OCR line)
            messages = to_chat_messages(image, prompt_for_sample(s, prompting))
            prompt_only = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            prompt_texts.append(prompt_only)
            texts.append(prompt_only + build_target_text(pick_answer(s)))
            img_inputs, _ = process_vision_info(messages)
            images_per_sample.append(img_inputs)

        flat_images = [img for imgs in images_per_sample for img in imgs]
        inputs = processor(text=texts, images=flat_images, padding=True, return_tensors="pt")

        # Measure the prompt length of EACH sample (individually, no padding) -> the boundary for label masking.
        prompt_lens = []
        for p_text, imgs in zip(prompt_texts, images_per_sample):
            enc = processor(text=[p_text], images=imgs, padding=False, return_tensors="pt")
            prompt_lens.append(int(enc["input_ids"].shape[1]))

        labels = build_labels(inputs["input_ids"].tolist(), prompt_lens,
                              inputs["attention_mask"].tolist())
        inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        return inputs

    return collate


# --------------------------------------------------------------------------- #
# 5) Training procedure
# --------------------------------------------------------------------------- #
def train(dataset: str, run_name: str, drive_root: str = DEFAULT_DRIVE_ROOT,
          data_file: Optional[str] = None, out_root: Optional[str] = None,
          adapter_root: Optional[str] = None,
          config: str = os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"),
          limit: Optional[int] = None, max_steps: Optional[int] = None,
          max_pixels: Optional[int] = None, dtype: Optional[str] = None,
          mode: Optional[str] = None, image_dir: Optional[str] = None,
          batch_size: Optional[int] = None, grad_accum: Optional[int] = None,
          grad_checkpointing: Optional[bool] = None, save_steps: Optional[int] = None,
          debug_crash_at_step: Optional[int] = None,
          epochs: Optional[float] = None, seed: Optional[int] = None,
          ocr_backend: Optional[str] = None, ocr_cache: Optional[str] = None,
          ocr_template: Optional[str] = None, ocr_max_chars: Optional[int] = None,
          ocr_min_conf: Optional[float] = None,
          lora_r: Optional[int] = None, lora_alpha: Optional[int] = None,
          lora_targets: Optional[str] = None,
          mix: Optional[List[Tuple[str, str]]] = None) -> Dict[str, Any]:
    """
    Load data -> load model + LoRA -> train -> save the adapter + train_log.json.

    Survives Colab disconnects: a checkpoint is saved every `save_steps` steps to
    <out_dir>/checkpoints/; re-running the SAME command -> automatically resumes from the latest checkpoint
    (after checking that the configuration + data signature matches). The adapter at the end of each epoch is saved separately
    in <adapter_dir>/epoch_<k>/ so the best epoch can be chosen on the dev set.
    """
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from src.data.vivqa_dataset import load_vivqa
    from src.models.vlm_loader import load_vlm_for_training

    if mix:
        # W11: mixed run — each part declares its own file + uses that dataset's default OCR cache
        if dataset or data_file or image_dir or ocr_cache:
            raise ValueError("--mix cannot be combined with --dataset / --data_file / image_dir / --ocr_cache")
        dataset_label = "mixed:" + "+".join(d for d, _ in mix)
    elif dataset not in DATASETS:
        raise ValueError(f"--dataset must be one of {list(DATASETS)}")
    else:
        dataset_label = dataset

    cfg = copy.deepcopy(load_config(config, max_pixels=max_pixels, dtype=dtype, mode=mode,
                                    batch_size=batch_size, grad_accum=grad_accum,
                                    grad_checkpointing=grad_checkpointing, epochs=epochs, seed=seed,
                                    lora_r=lora_r, lora_alpha=lora_alpha, lora_targets=lora_targets))
    cfg["run"]["name"] = run_name
    seed = cfg["run"]["seed"]
    set_seed(seed)
    _log(f"   LoRA: r={cfg['lora']['r']} alpha={cfg['lora']['lora_alpha']} "
         f"target_modules={cfg['lora']['target_modules']}")

    if not mix:
        data_file = data_file or os.path.join(drive_root, DATASETS[dataset]["train_rel"])
    out_dir = os.path.join(out_root or os.path.join(drive_root, "experiments"), run_name)
    adapter_dir = os.path.join(adapter_root or os.path.join(drive_root, "adapters"), run_name)

    _log(f"== {run_name} | dataset={dataset_label} | mode={cfg['prompting']['mode']} | seed={seed}")
    for ds_, f_ in (mix or [(dataset, data_file)]):
        _log(f"   data : {ds_}: {f_}")
    _log(f"   out  : {out_dir}")
    _log(f"   adapt: {adapter_dir}")

    # --- Data ---
    parts_meta = None
    if mix:
        mixed = prepare_mixed(cfg, mix, drive_root, limit, ocr_backend, ocr_template, ocr_max_chars, ocr_min_conf)
        samples, dropped, parts_meta = mixed["samples"], mixed["dropped"], mixed["parts"]
        ocr_stats, data_sha = mixed["ocr_stats"], mixed["data_sha"]
        for p in parts_meta:
            _log(f"   {p['dataset']}: {p['num_samples']} samples (dropped {p['num_dropped']}) | sha256 {p['data_file_sha256'][:12]}")
        _log(f"   TOTAL {len(samples)} train samples, interleaved ({MIX_ORDER_NOTE})")
        if ocr_stats:
            o = cfg["prompting"]["ocr"]
            _log(f"   OCR: {o['cache_file']} ({o['backend']}) | template {o['template']} | max_chars {o['max_chars']} | "
                 f"min_conf {o['min_conf']} | % samples with an OCR line: "
                 + ", ".join(f"{d} {s['pct_samples_with_text']}%" for d, s in ocr_stats.items()))
    else:
        if image_dir is None:
            from src.eval.run_baseline import prepare_images
            image_dir = prepare_images(dataset, drive_root)
        samples = load_vivqa(data_file, image_dir=image_dir, max_samples=limit)
        samples, dropped = filter_trainable(samples)
        if not samples:
            raise ValueError("No trainable samples left after filtering")
        check_drop_ratio(len(samples), len(dropped), image_dir)
        _log(f"   {len(samples)} train samples (dropped {len(dropped)} samples missing image/answer)")
        ocr_stats = attach_ocr_for_training(cfg, samples, drive_root, dataset, ocr_backend, ocr_cache,
                                            ocr_template, ocr_max_chars, ocr_min_conf)
        if ocr_stats:
            o = cfg["prompting"]["ocr"]
            _log(f"   OCR: {o['cache_file']} ({o['backend']}) | template {o['template']} | max_chars {o['max_chars']} | "
                 f"min_conf {o['min_conf']} | {ocr_stats['pct_samples_with_text']}% samples with text")
        data_sha = _sha256(data_file)

    # --- Resume or start fresh? (checked BEFORE the 4-minute model load) ---
    t = cfg["training"]
    if save_steps is not None:
        t["save_steps"] = int(save_steps)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    sig = run_signature(cfg, data_sha, len(samples), limit, max_steps)
    sig_existed = check_or_write_signature(out_dir, sig)
    resume_from = find_resume_checkpoint(ckpt_dir)
    if resume_from:
        _log(f"   ↻ RESUMING from {os.path.basename(resume_from)} (configuration signature matches)")
    elif sig_existed:
        _log("   signature matches but no complete checkpoint yet -> retrain from scratch")

    # --- Model + LoRA (PEFT-only; the constraint lives in vlm_loader) ---
    _log("   loading model + attaching LoRA...")
    model, processor = load_vlm_for_training(cfg)
    model.config.use_cache = False                  # required when gradient checkpointing is enabled
    # W10: check LoRA is attached in the right places (nothing in the vision tower, every suffix on all layers, parameter count = hand calculation)
    # -> an error here only costs ≈ 4 minutes of model loading, not 3 hours of training with a wrong configuration.
    from src.adaptation.lora_targets import audit_lora_modules
    lora_audit = audit_lora_modules(model, cfg)
    _log(f"   LoRA audit: {lora_audit['n_modules']} layers {lora_audit['by_tower']} | {lora_audit['by_suffix']} | "
         f"LoRA params {lora_audit['lora_params_counted']:,} (hand-computed {lora_audit['lora_params_expected']})")
    # Parameter count: for a 4-bit model, p.numel() UNDERCOUNTS because 2 values are packed
    # into 1 byte. PEFT has a dedicated function that handles this correctly -> preferred; we count ourselves only if it is missing.
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
        count_method = "peft.get_nb_trainable_parameters (4-bit aware)"
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        count_method = "p.numel() (CẢNH BÁO: đếm thiếu nếu model 4-bit)"

    # --- Training arguments ---
    compute_dtype = cfg["model"].get("torch_dtype", "float16")
    sched = plan_schedule(len(samples), t["per_device_batch_size"],
                          t["gradient_accumulation_steps"], t["epochs"],
                          t.get("warmup_ratio", 0.0), max_steps)
    _log(f"   schedule: {sched['total_steps']} steps in total "
         f"({sched['steps_per_epoch']} steps/epoch), warmup {sched['warmup_steps']} steps")

    ta_kwargs = dict(
        output_dir=os.path.join(out_dir, "checkpoints"),
        per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"],
        warmup_steps=sched["warmup_steps"],          # transformers 5.x removed warmup_ratio
        weight_decay=t["weight_decay"],
        logging_steps=t["logging_steps"],
        # a smoke run (max_steps) does NOT save by default, unless --save_steps is passed (to test resume)
        save_strategy="no" if (max_steps and save_steps is None) else t.get("save_strategy", "steps"),
        save_steps=t.get("save_steps", 200),
        save_total_limit=t.get("save_total_limit", 2),
        gradient_checkpointing=t["gradient_checkpointing"],
        num_train_epochs=t["epochs"],
        max_steps=max_steps if max_steps else -1,
        fp16=(compute_dtype == "float16"),
        bf16=(compute_dtype == "bfloat16"),
        seed=seed,
        remove_unused_columns=False,                # our samples are self-defined dicts
        report_to="none",
        dataloader_num_workers=2,
    )
    # Defensive layer: the TrainingArguments API changes across versions. Drop unsupported arguments
    # support it and report CLEARLY, instead of letting the script die midway after a 4-minute model load.
    import dataclasses
    supported = {f.name for f in dataclasses.fields(TrainingArguments)}
    unsupported = sorted(set(ta_kwargs) - supported)
    if unsupported:
        _log(f"   ⚠️ the installed transformers does not accept: {unsupported} -> skipped (recorded in the log)")
    args = TrainingArguments(**{k: v for k, v in ta_kwargs.items() if k in supported})

    class EpochAdapterSaver(TrainerCallback):
        """Save the adapter (LoRA only, a few tens of MB) at the end of each epoch -> choose the epoch on dev."""
        def on_epoch_end(self, _args, state, _control, model=None, **_kw):
            k = int(round(state.epoch or 0))
            if model is not None and k >= 1:
                path = os.path.join(adapter_dir, f"epoch_{k}")
                model.save_pretrained(path)
                _log(f"   💾 adapter epoch {k} -> {path}")

    class DebugCrash(TrainerCallback):
        """ONLY for testing resume: simulates a Colab disconnect at a fixed step."""
        def on_step_end(self, _args, state, _control, **_kw):
            if debug_crash_at_step and state.global_step >= debug_crash_at_step:
                raise RuntimeError(f"[debug] simulating a disconnect at step {state.global_step}")

    callbacks = [EpochAdapterSaver()] + ([DebugCrash()] if debug_crash_at_step else [])
    trainer = Trainer(model=model, args=args, train_dataset=samples,
                      data_collator=make_collate_fn(processor, cfg), callbacks=callbacks)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume_from)
    elapsed = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3

    # --- Save the adapter (LoRA ONLY, a few tens of MB — not the whole model) ---
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    # --- Reproducibility log ---
    # Steps run IN THIS SESSION (when resuming, minus the work done before the checkpoint) -> correct s/step
    start_step = int(os.path.basename(resume_from)[len(CKPT_PREFIX):]) if resume_from else 0
    steps = max(int(trainer.state.global_step) - start_step, 0) or int(max_steps or 0)
    meta = {
        "run_name": run_name,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_label,
        "data_file": (None if mix else
                      os.path.relpath(data_file, drive_root) if data_file.startswith(drive_root) else data_file),
        "data_file_sha256": data_sha,
        "num_samples": len(samples),
        "num_dropped": len(dropped),
        "answer_policy": "đáp án đầu tiên trong trường answers",
        "prompting_mode": cfg["prompting"]["mode"],
        "ocr": (None if not ocr_stats else
                {**cfg["prompting"]["ocr"], "stats_by_dataset": ocr_stats} if mix else
                {**cfg["prompting"]["ocr"], "stats": ocr_stats}),
        "model_id": cfg["model"]["model_id"],
        "max_pixels": cfg["model"]["max_pixels"],
        "min_pixels": cfg["model"]["min_pixels"],
        "torch_dtype": compute_dtype,
        "quantization": cfg["quantization"],
        "lora": cfg["lora"],
        "lora_audit": lora_audit,
        "training": {**t, "max_steps": max_steps, "limit": limit, **sched,
                     "unsupported_training_args": unsupported},
        "run_signature_sha256": sig["sha256"],
        **({"data_parts": parts_meta, "mix_order": MIX_ORDER_NOTE} if mix else {}),
        "resumed_from": os.path.basename(resume_from) if resume_from else None,
        "cost_note": ("cost chỉ tính PHIÊN CUỐI (đã chạy tiếp từ checkpoint)" if resume_from
                      else "cost tính trọn run"),
        "epoch_adapters": sorted(d for d in (os.listdir(adapter_dir) if os.path.isdir(adapter_dir) else [])
                                 if d.startswith("epoch_")),
        "peft_only": True,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / max(total, 1), 4),
        "param_count_method": count_method,
        "seed": seed,
        "git_commit": git_commit(),
        "config_file": os.path.relpath(config, REPO_ROOT),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            "platform": platform.platform(),
        },
        "cost": {
            "train_runtime_sec": round(result.metrics.get("train_runtime", elapsed), 1),
            "steps": steps,
            "global_step": int(trainer.state.global_step),
            "sec_per_step": round(result.metrics.get("train_runtime", elapsed) / max(steps, 1), 3),
            "peak_vram_gb": round(peak_vram_gb, 2),
            **session_losses(result.metrics.get("train_loss", float("nan")),
                             int(trainer.state.global_step), steps, trainer.state.log_history),
        },
        "adapter_dir": adapter_dir,
    }
    try:
        import transformers, peft
        meta["versions"] = {"transformers": transformers.__version__,
                            "torch": torch.__version__, "peft": peft.__version__}
    except Exception:
        meta["versions"] = "unavailable"

    _write_json(os.path.join(out_dir, "train_log.json"),
                {"meta": meta, "log_history": trainer.state.log_history})

    c = meta["cost"]
    eff_batch = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
    _log(f"== DONE: {c['steps']} steps | {c['sec_per_step']}s/step | "
         f"{c['sec_per_step'] / max(eff_batch, 1):.2f}s/sample | effective batch {eff_batch} | "
         f"grad_ckpt={t['gradient_checkpointing']} | peak VRAM {c['peak_vram_gb']} GB | "
         f"loss {c['final_loss']}")
    _log(f"   trainable {trainable:,} / {total:,} ({meta['trainable_pct']}%) -> PEFT-only OK")
    _log(f"   adapter -> {adapter_dir}")
    _log(f"   log     -> {out_dir}/train_log.json")
    return {"meta": meta}


# --------------------------------------------------------------------------- #
# 6) Offline tests — NO torch, GPU or network needed
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    # (a) label masking: prompt masked, answer kept, padding masked
    ids = [[10, 11, 12, 20, 21, 0, 0],
           [10, 11, 12, 13, 30, 31, 32]]
    attn = [[1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1]]
    labels = build_labels(ids, prompt_lens=[3, 4], attention_rows=attn)
    assert labels[0] == [-100, -100, -100, 20, 21, -100, -100], labels[0]
    assert labels[1] == [-100, -100, -100, -100, 30, 31, 32], labels[1]

    # (b) prompt longer than the sequence -> must raise an error, never truncate silently
    try:
        build_labels([[1, 2]], [5], [[1, 1]])
        raise AssertionError("overlong prompt_len not blocked")
    except ValueError:
        pass

    # (c) a fully masked sample (empty answer) -> must raise an error
    try:
        build_labels([[1, 2, 3]], [3], [[1, 1, 1]])
        raise AssertionError("fully masked sample not blocked")
    except ValueError:
        pass

    # (d) sample counts differ -> error
    try:
        build_labels([[1, 2]], [1, 1], [[1, 1]])
        raise AssertionError("sample-count mismatch not blocked")
    except ValueError:
        pass

    # (d2) convert the training schedule: warmup ratio -> number of steps
    sc = plan_schedule(n_samples=200, batch_size=2, grad_accum=8, epochs=3,
                       warmup_ratio=0.03)
    assert sc["steps_per_epoch"] == 13, sc          # ceil(200/16)
    assert sc["total_steps"] == 39, sc              # 13 * 3
    assert sc["warmup_steps"] == 1, sc              # round(0.03*39)=1, minimum floor 1
    sc = plan_schedule(200, 2, 8, 3, 0.03, max_steps=30)
    assert sc["total_steps"] == 30 and sc["warmup_steps"] == 1, sc
    sc = plan_schedule(100000, 2, 8, 3, 0.03)
    # round(0.03*18750) = round(562.5) = 562 — Python rounds .5 to the EVEN number
    assert sc["total_steps"] == 18750 and sc["warmup_steps"] == 562, sc
    assert plan_schedule(200, 2, 8, 3, 0.0)["warmup_steps"] == 0   # warmup disabled

    # (e) the target text always ends with the end-of-turn token
    assert build_target_text("  màu   đỏ ") == "màu đỏ" + QWEN_TURN_END
    try:
        build_target_text("   ")
        raise AssertionError("empty answer not blocked")
    except ValueError:
        pass

    # (f) choose the answer + drop samples that cannot be trained
    assert pick_answer({"answers": ["hai", "2"]}) == "hai"
    here = os.path.abspath(__file__)
    keep, dropped = filter_trainable([
        {"question_id": "a", "answers": ["đỏ"], "image_path": here},          # keep
        {"question_id": "b", "answers": [" "], "image_path": here},           # empty answer
        {"question_id": "c", "answers": ["xanh"], "image_path": "/khong/co"},  # missing image
    ])
    assert [s["question_id"] for s in keep] == ["a"], keep
    assert sorted(dropped) == ["b", "c"], dropped

    # (g) resume: choose the latest COMPLETE checkpoint, skip partial records / unknown names
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "checkpoints")
        assert find_resume_checkpoint(ck) is None                  # folder does not exist yet
        for name, complete in [("checkpoint-200", True), ("checkpoint-400", True),
                               ("checkpoint-600", False), ("checkpoint-abc", True), ("runs", True)]:
            os.makedirs(os.path.join(ck, name))
            if complete:
                open(os.path.join(ck, name, "trainer_state.json"), "w").close()
        assert os.path.basename(find_resume_checkpoint(ck)) == "checkpoint-400"

        # (h) run signature: same configuration -> match; changed computation -> blocked; changed storage -> still matches
        cfg = {"run": {"name": "a", "seed": 42}, "model": {"max_pixels": 401408},
               "training": {"epochs": 3, "learning_rate": 2e-4, "save_steps": 200}}
        sig = run_signature(cfg, "sha", 100, None, None)
        assert check_or_write_signature(td, sig) is False          # first time: write
        assert check_or_write_signature(td, sig) is True           # next time: matches
        cfg2 = copy.deepcopy(cfg); cfg2["run"]["name"] = "b"; cfg2["training"]["save_steps"] = 50
        assert run_signature(cfg2, "sha", 100, None, None)["sha256"] == sig["sha256"]
        for bad in [run_signature({**cfg, "training": {**cfg["training"], "learning_rate": 1e-4}},
                                  "sha", 100, None, None),
                    run_signature(cfg, "sha_khac", 100, None, None),
                    run_signature(cfg, "sha", 100, None, 30)]:
            try:
                check_or_write_signature(td, bad)
                raise AssertionError("continuing with a different configuration/data not blocked")
            except ValueError:
                pass

    # more than 1% of samples dropped -> stop (W07: a half-copied image folder once dropped 100% of samples)
    check_drop_ratio(10799, 0); check_drop_ratio(10799, 100)
    for bad in [(10000, 799), (0, 10799)]:
        try:
            check_drop_ratio(*bad)
            raise AssertionError(f"{bad} not blocked")
        except ValueError:
            pass
    _log("drop guard OK")

    # --epochs overrides the schedule: preliminary B2, 1 epoch ViVQA = ceil(10,799 / 16) = 675 steps; part of the signature
    cfg1 = load_config(os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"), epochs=1)
    assert cfg1["training"]["epochs"] == 1.0
    assert plan_schedule(10799, 2, 8, 1, 0.03)["total_steps"] == 675, plan_schedule(10799, 2, 8, 1, 0.03)
    cfg3 = load_config(os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"))
    assert run_signature(cfg1, "sha", 10799, None, None)["sha256"] != run_signature(cfg3, "sha", 10799, None, None)["sha256"]
    _log("epochs override OK")

    # W09 --seed: overrides run.seed; a different seed -> a different signature; not passed -> old signature unchanged
    cfg_s42 = load_config(os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"), epochs=1)
    cfg_s43 = load_config(os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"), epochs=1, seed=43)
    assert cfg_s42["run"]["seed"] == 42 and cfg_s43["run"]["seed"] == 43
    assert run_signature(cfg_s42, "sha", 8000, None, None)["sha256"] == run_signature(cfg1, "sha", 8000, None, None)["sha256"]
    assert run_signature(cfg_s43, "sha", 8000, None, None)["sha256"] != run_signature(cfg_s42, "sha", 8000, None, None)["sha256"]
    assert run_signature(load_config(os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"), epochs=1, seed=42),
                         "sha", 8000, None, None)["sha256"] == run_signature(cfg_s42, "sha", 8000, None, None)["sha256"]
    _log("seed override OK")

    # W10 --lora_r / --lora_alpha / --lora_targets: not passed -> old signature unchanged;
    # change r -> alpha = 2r; preset all_linear_llm -> regex; preset attn r16 == old configuration (same computation)
    from src.adaptation.lora_targets import ALL_LINEAR_LLM_REGEX
    cp = os.path.join(REPO_ROOT, "configs/qwen_lora.yaml")
    sig = lambda c: run_signature(c, "sha", 8000, None, None)["sha256"]
    c_old = load_config(cp, epochs=1)
    assert c_old["lora"]["r"] == 16 and c_old["lora"]["lora_alpha"] == 32
    assert sig(load_config(cp, epochs=1, lora_targets="attn", lora_r=16)) == sig(c_old)
    c_r64 = load_config(cp, epochs=1, lora_r=64)
    assert (c_r64["lora"]["r"], c_r64["lora"]["lora_alpha"]) == (64, 128) and sig(c_r64) != sig(c_old)
    c_al4 = load_config(cp, epochs=1, lora_targets="all_linear_llm", lora_r=4)
    assert c_al4["lora"]["target_modules"] == ALL_LINEAR_LLM_REGEX and c_al4["lora"]["lora_alpha"] == 8
    assert len({sig(c_old), sig(c_r64), sig(c_al4)}) == 3
    assert load_config(cp, lora_r=8, lora_alpha=32)["lora"]["lora_alpha"] == 32
    assert load_config(cp)["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    _log("lora override OK")

    # loss after resume: transformers divides the total loss of 7 steps by global_step 12 -> must be corrected
    sl = session_losses(0.8226, 12, 7, [{"loss": 1.6}, {"loss": "1.451"}, {"train_loss": 0.8}])
    assert abs(sl["final_loss"] - 1.4102) < 1e-3 and sl["last_logged_loss"] == 1.451, sl
    assert session_losses(1.2, 30, 30, [])["final_loss"] == 1.2   # no resume -> keep unchanged
    _log("session_losses OK")

    _selftest_ocr()
    _selftest_mix()

    _log("SELFTEST OK")


def _selftest_ocr() -> None:
    """W08: B3 (OCR) and B2-sub (no OCR) have different signatures; train prompt == eval prompt; misuse -> error."""
    import tempfile
    from src.data.ocr import MockOCREngine, build_ocr_cache, images_of
    from src.data.vivqa_dataset import load_vivqa
    from src.prompting.builder import prompt_for_sample
    from src.eval.run_eval import run_evaluation
    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "img")
        os.makedirs(img)
        recs = [{"question_id": f"q{i}", "question": f"hỏi {i}?", "answers": ["đáp"], "image": f"{i}.jpg"}
                for i in range(3)]
        for r in recs:
            open(os.path.join(img, r["image"]), "wb").close()
        data = os.path.join(td, "train.json")
        _write_json(data, recs)
        build_ocr_cache(images_of([data], img), MockOCREngine(),
                        os.path.join(td, "data/vitextvqa_official/ocr/mock.json"))
        cfg_path = os.path.join(REPO_ROOT, "configs/qwen_lora.yaml")
        base = load_config(cfg_path, epochs=1)
        s_plain = load_vivqa(data, image_dir=img)
        assert attach_ocr_for_training(copy.deepcopy(base), s_plain, td, "vitextvqa_official",
                                       None, None, None, None, None) is None
        sig_plain = run_signature(base, "sha", 3, None, None)["sha256"]
        assert sig_plain == run_signature(load_config(cfg_path, epochs=1), "sha", 3, None, None)["sha256"]
        cfg_ocr = load_config(cfg_path, epochs=1, mode="ocr")
        s_ocr = load_vivqa(data, image_dir=img)
        st = attach_ocr_for_training(cfg_ocr, s_ocr, td, "vitextvqa_official", "mock", None, None, None, None)
        assert st["n_samples"] == 3 and cfg_ocr["prompting"]["ocr"]["template"] == "v1"
        assert run_signature(cfg_ocr, "sha", 3, None, None)["sha256"] != sig_plain
        # training prompt (collate) == eval prompt (run_evaluation) for the same sample
        p_train = prompt_for_sample(s_ocr[0], cfg_ocr["prompting"])
        assert p_train.startswith("Văn bản đọc được trong ảnh: MOCK 0.jpg") and p_train.endswith("Câu hỏi: hỏi 0?")
        seen = []
        ecfg = {**cfg_ocr, "data": {"dataset_name": "x"}, "eval": {"primary_metrics": ["exact_match"]}}
        run_evaluation(None, None, s_ocr[:1], ecfg, verbose_every=0,
                       generate_fn=lambda m, p, i, t, max_new_tokens=32: seen.append(t) or "đáp")
        assert seen == [p_train], (seen, p_train)
        for bad in [dict(mode=None, backend="mock"), dict(mode="ocr", backend=None)]:
            try:
                attach_ocr_for_training(load_config(cfg_path, mode=bad["mode"]), load_vivqa(data, image_dir=img),
                                        td, "vitextvqa_official", bad["backend"], None, None, None, None)
                raise AssertionError(f"{bad} not blocked")
            except ValueError:
                pass
    _log("ocr (train) OK")


def _selftest_mix() -> None:
    """W11: mixed run — each part receives EXACTLY the OCR it gets when trained alone; image without text -> prompt = zero-shot;
    OCR settings differing across datasets -> stop; reproducible interleaving; signature differs from single runs."""
    import tempfile
    from src.data.ocr import MockOCREngine, build_ocr_cache, images_of, load_ocr_cache, save_ocr_cache
    from src.data.vivqa_dataset import load_vivqa
    from src.prompting.builder import build_prompt, prompt_for_sample

    # (a) parse_mix
    assert parse_mix(["vivqa=a.json", "vitextvqa_official=b.json"]) == [("vivqa", "a.json"), ("vitextvqa_official", "b.json")]
    for bad in (["vivqa=a.json"], ["vivqa=a.json", "vivqa=b.json"], ["xyz=a.json", "vivqa=b.json"],
                ["vivqa", "vitextvqa_official=b.json"], ["vivqa=", "vitextvqa_official=b.json"]):
        try:
            parse_mix(bad)
            raise AssertionError(f"--mix {bad} not blocked")
        except ValueError:
            pass

    # (b) shuffle: reproducible, well mixed, no sample lost or duplicated
    a = [{"question_id": f"a{i}", "source_dataset": "A"} for i in range(100)]
    b = [{"question_id": f"b{i}", "source_dataset": "B"} for i in range(100)]
    s1, s2 = shuffle_mixed(a + b, 42), shuffle_mixed(a + b, 42)
    assert [x["question_id"] for x in s1] == [x["question_id"] for x in s2]
    assert sorted(x["question_id"] for x in s1) == sorted(x["question_id"] for x in a + b)
    assert 20 <= sum(x["source_dataset"] == "A" for x in s1[:64]) <= 44, "the first 64 samples are not evenly mixed"
    assert [x["question_id"] for x in shuffle_mixed(a + b, 43)] != [x["question_id"] for x in s1]

    with tempfile.TemporaryDirectory() as td:
        img = {}
        files = {}
        for ds, n in (("vivqa", 4), ("vitextvqa_official", 3)):
            img[ds] = os.path.join(td, f"img_{ds}")
            os.makedirs(img[ds])
            recs = [{"question_id": f"{ds}_{i}", "question": f"{ds} hỏi {i}?", "answers": ["đáp"],
                     "image": f"{ds}_{i}.jpg"} for i in range(n)]
            for r in recs:
                open(os.path.join(img[ds], r["image"]), "wb").close()
            files[ds] = os.path.join(td, "data", ds, "train.json")
            _write_json(files[ds], recs)
            cache_path = os.path.join(td, "data", ds, "ocr", "mock.json")
            build_ocr_cache(images_of([files[ds]], img[ds]), MockOCREngine(), cache_path)
            if ds == "vivqa":               # image vivqa_0 has NO text (like a normal COCO image)
                c = load_ocr_cache(cache_path)
                c["images"]["vivqa_0.jpg"]["lines"] = []
                save_ocr_cache(c, cache_path)
        cp = os.path.join(REPO_ROOT, "configs/qwen_lora.yaml")
        mix = [("vivqa", "data/vivqa/train.json"), ("vitextvqa_official", "data/vitextvqa_official/train.json")]

        cfg_mix = load_config(cp, epochs=1, mode="ocr")
        r = prepare_mixed(cfg_mix, mix, td, None, "mock", None, None, None, image_dirs=img)
        assert len(r["samples"]) == 7 and not r["dropped"]
        assert [(p["dataset"], p["num_samples"]) for p in r["parts"]] == [("vivqa", 4), ("vitextvqa_official", 3)]
        assert {s["source_dataset"] for s in r["samples"]} == {"vivqa", "vitextvqa_official"}
        o = cfg_mix["prompting"]["ocr"]
        assert set(o["subset_sha256_by_dataset"]) == {"vivqa", "vitextvqa_official"} and o["template"] == "v1"

        # (c) the ViTextVQA part gets EXACTLY the same OCR as the single run (B3) -> same fingerprint; single-dataset data has a different signature
        for ds in ("vivqa", "vitextvqa_official"):
            cfg_one = load_config(cp, epochs=1, mode="ocr")
            st = attach_ocr_for_training(cfg_one, load_vivqa(files[ds], image_dir=img[ds]), td, ds,
                                         "mock", None, None, None, None)
            assert o["subset_sha256_by_dataset"][ds] == st["subset_sha256"], ds
            assert r["ocr_stats"][ds]["subset_sha256"] == st["subset_sha256"]
            assert run_signature(cfg_mix, r["data_sha"], 7, None, None)["sha256"] != \
                   run_signature(cfg_one, _sha256(files[ds]), 7, None, None)["sha256"]
        assert r["data_sha"] == mixed_data_sha([("vivqa", _sha256(files["vivqa"])),
                                                ("vitextvqa_official", _sha256(files["vitextvqa_official"]))])

        # (d) rule S2: image without text -> prompt IDENTICAL to zero-shot (= the input of C1); image with text -> add the OCR line
        by_id = {s["question_id"]: s for s in r["samples"]}
        assert prompt_for_sample(by_id["vivqa_0"], cfg_mix["prompting"]) == build_prompt("vivqa hỏi 0?", mode="zero_shot")
        assert prompt_for_sample(by_id["vivqa_1"], cfg_mix["prompting"]).startswith("Văn bản đọc được trong ảnh: MOCK vivqa_1.jpg")

        # (e) re-running the same command -> same signature (resumable); OCR differs between the 2 datasets -> stop
        cfg_again = load_config(cp, epochs=1, mode="ocr")
        r2 = prepare_mixed(cfg_again, mix, td, None, "mock", None, None, None, image_dirs=img)
        assert run_signature(cfg_again, r2["data_sha"], 7, None, None)["sha256"] == \
               run_signature(cfg_mix, r["data_sha"], 7, None, None)["sha256"]
        c = load_ocr_cache(os.path.join(td, "data", "vivqa", "ocr", "mock.json"))
        c["engine_info"] = {**c.get("engine_info", {}), "det_model": "KHAC"}
        save_ocr_cache(c, os.path.join(td, "data", "vivqa", "ocr", "mock.json"))
        try:
            prepare_mixed(load_config(cp, epochs=1, mode="ocr"), mix, td, None, "mock", None, None, None, image_dirs=img)
            raise AssertionError("OCR engine mismatch between the 2 datasets not blocked")
        except ValueError:
            pass
    _log("mix (W11) OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LoRA/QLoRA cho Qwen2.5-VL (PEFT-only).")
    ap.add_argument("--dataset", choices=list(DATASETS))
    ap.add_argument("--run_name", help="Output folder name, e.g. W06_smoke_qlora_qwen25vl_vivqa_mp512_seed42")
    ap.add_argument("--drive_root", default=DEFAULT_DRIVE_ROOT)
    ap.add_argument("--data_file", default=None, help="Override the default train file")
    ap.add_argument("--out_root", default=None, help="Default <drive_root>/experiments")
    ap.add_argument("--adapter_root", default=None, help="Default <drive_root>/adapters")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="Take only the first N samples (smoke run)")
    ap.add_argument("--max_steps", type=int, default=None, help="Stop after N steps (smoke run)")
    ap.add_argument("--max_pixels", type=int, default=None, help="Override model.max_pixels")
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--mode", default=None, help="Override prompting.mode")
    ap.add_argument("--batch_size", type=int, default=None, help="Override training.per_device_batch_size")
    ap.add_argument("--grad_accum", type=int, default=None, help="Override training.gradient_accumulation_steps")
    ap.add_argument("--grad_checkpointing", default=None, choices=["on", "off"],
                    help="Enable/disable gradient checkpointing (off = faster, more VRAM)")
    ap.add_argument("--save_steps", type=int, default=None,
                    help="Override training.save_steps; for a smoke run (--max_steps) this ENABLES checkpoint saving")
    ap.add_argument("--debug_crash_at_step", type=int, default=None,
                    help="ONLY for testing resume: simulate a Colab disconnect at step N")
    ap.add_argument("--epochs", type=float, default=None,
                    help="Override training.epochs (e.g. 1 for a preliminary B2); also changes the learning-rate schedule")
    ap.add_argument("--seed", type=int, default=None,
                    help="Override run.seed (config default = 42); W09 measures stability across seeds")
    ap.add_argument("--ocr_backend", default=None, help="OCR cache backend (paddleocr | paddledet_vietocr); requires --mode ocr")
    ap.add_argument("--ocr_cache", default=None, help="Override the OCR cache path")
    ap.add_argument("--ocr_template", default=None, help="OCR line template (v1 | v2); default v1")
    ap.add_argument("--ocr_max_chars", type=int, default=None, help="Truncate OCR text beyond N characters; default 600")
    ap.add_argument("--ocr_min_conf", type=float, default=None, help="Drop OCR lines with confidence < threshold; default 0")
    ap.add_argument("--lora_r", type=int, default=None,
                    help="W10 ablation H4: override lora.r; if --lora_alpha is not given then alpha = 2·r")
    ap.add_argument("--lora_alpha", type=int, default=None, help="Override lora.lora_alpha")
    ap.add_argument("--lora_targets", default=None, choices=["attn", "all_linear_llm"],
                    help="W10 ablation H3: attn = q,k,v,o (old default); all_linear_llm = adds gate,up,down "
                         "ONLY in the LLM (regex, nothing leaks into vision)")
    ap.add_argument("--mix", action="append", default=None, metavar="DATASET=FILE",
                    help="W11 shared adapter: repeat once per dataset, e.g. --mix vivqa=data/vivqa/train.json "
                         "--mix vitextvqa_official=data/vitextvqa_official/train_subset8000_byimage_seed42.json "
                         "(FILE relative to --drive_root). Replaces --dataset/--data_file")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return
    mix = parse_mix(a.mix) if a.mix else None
    if not a.run_name or not (a.dataset or mix):
        ap.error("--run_name and (--dataset or --mix) are required (unless --selftest)")
    if mix and (a.dataset or a.data_file):
        ap.error("--mix cannot be combined with --dataset / --data_file")
    train(a.dataset, a.run_name, mix=mix, drive_root=a.drive_root, data_file=a.data_file,
          out_root=a.out_root, adapter_root=a.adapter_root, config=a.config,
          limit=a.limit, max_steps=a.max_steps, max_pixels=a.max_pixels,
          dtype=a.dtype, mode=a.mode, batch_size=a.batch_size, grad_accum=a.grad_accum,
          grad_checkpointing=None if a.grad_checkpointing is None else (a.grad_checkpointing == "on"),
          save_steps=a.save_steps, debug_crash_at_step=a.debug_crash_at_step, epochs=a.epochs, seed=a.seed,
          ocr_backend=a.ocr_backend, ocr_cache=a.ocr_cache, ocr_template=a.ocr_template,
          ocr_max_chars=a.ocr_max_chars, ocr_min_conf=a.ocr_min_conf,
          lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_targets=a.lora_targets)


if __name__ == "__main__":
    main()
