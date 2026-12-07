"""
run_baseline.py — Inference script shared by every ViVQA-VLM dataset.

Runs 1 model (per configs/qwen_lora.yaml) on 1 normalised data file, in BATCHES:
  - each batch is written to Drive immediately: <out_root>/<run_name>/chunks/chunk_XX.json (written as .tmp then renamed)
  - Colab disconnects -> re-run the same command, finished batches are skipped automatically (with an id check)
  - merge -> compute EM / VQA-Acc / ANLS over everything -> metrics.json + predictions.json

Supported datasets:
  vivqa               data/vivqa/test.json                                images: copied from Drive -> /content
  vitextvqa_official  data/vitextvqa_official/test_subset2000_seed42.json images: unzipped -> /content

How to run (Colab, GPU):
  !python -u -m src.eval.run_baseline --dataset vitextvqa_official \
        --run_name W05_zeroshot_qwen25vl_vitextvqa_test2000_seed42
  (-u so that progress logs appear immediately instead of at the end)
Backbone variants (W07 R1, only for checking against the paper / backbone ablation — they do NOT replace the baseline):
  --variant qwen2vl7b_paper   Qwen2-VL-7B-Instruct, bf16, no quantisation, default resolution
  --variant qwen2vl7b_b1cfg   Qwen2-VL-7B-Instruct, exactly the B1 configuration (4-bit NF4, 512 tokens)
  The base config must still be the frozen W07 version; variants override EXPLICITLY and are part of run_signature.
OCR-enhanced prompting (W08, "with / without OCR" ablation):
  --mode ocr --ocr_backend paddleocr [--ocr_template v1 --ocr_max_chars 600 --ocr_min_conf 0.0]
  -> reads the OCR cache <drive>/data/<dataset>/ocr/<backend>.json (built with `python -m src.data.ocr`);
  an image missing from the cache = error. The OCR settings + the fingerprint of the cache part used are part of run_signature.
Few-shot control (W07, "zero-shot vs prompt-optimized vs QLoRA" ablation):
  --few_shot_k 5 [--few_shot_seed 42]  -> few_shot mode, k TEXT-ONLY (question, answer) examples from TRAIN,
  chosen deterministically (spread evenly over question_type), written verbatim into run_signature.
Offline test (no GPU, no network):
  python -m src.eval.run_baseline --selftest
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from src.data.ocr import OCR_DEFAULTS, default_cache_path, setup_ocr_prompting
from src.data.vivqa_dataset import load_vivqa
from src.eval.metrics import evaluate_predictions
from src.prompting.builder import OCR_MODES
from src.eval.run_eval import run_evaluation, generate_answer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/ViVQA-VLM"
DATASETS = {
    "vivqa": {"data_rel": "data/vivqa/test.json", "train_rel": "data/vivqa/train.json"},
    "vitextvqa_official": {"data_rel": "data/vitextvqa_official/test_subset2000_seed42.json",
                           "train_rel": "data/vitextvqa_official/train.json"},
}
# Standard configuration — frozen in W07 on an L4 GPU (notebook 05, experiments/W07_config_freeze_L4_seed42/):
#   bf16: no overflow as with fp16 (23/23 broken questions reproduced on both T4 and L4), 1.71x faster than fp32,
#         regression on 1/50 control questions compared with fp32 (pre-registered rule: <= 2).
#   512 tokens: training ViTextVQA at 1,280 tokens is 1.91x slower (pre-registered rule: choose 1,280 if <= 1.5x).
# History: W05 used float16 (commit 37da80a) -> shown to cause errors, NOT used for comparison.
CANONICAL = {"max_pixels": 401408, "torch_dtype": "bfloat16"}
CANONICAL_QUANT = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": "bfloat16"}

# W07 R1 — compare with the "QwenVL-7b" row in Table 7 of the ViTextVQA paper (Nguyen et al., 2025; 100 test questions, zero-shot,
# prompt/checkpoint not published; the paper body cites Qwen2-VL -> Qwen2-VL-7B-Instruct chosen).
# The project baseline is STILL Qwen2.5-VL-3B; these variants are only used for R1 and the "different backbone" ablation.
QWEN2VL7B = "Qwen/Qwen2-VL-7B-Instruct"
MODEL_VARIANTS: Dict[str, Dict[str, Any]] = {
    "qwen2vl7b_paper": {
        "model": {"backbone": "qwen2_vl", "model_id": QWEN2VL7B, "torch_dtype": "bfloat16",
                  "min_pixels": None, "max_pixels": None,          # None = processor default
                  "oom_fallback_max_pixels": 1003520},             # 1,280 tokens; used only when one image overflows VRAM (logged)
        "quantization": {"enabled": False},
        "why": "gần paper nhất có thể: bf16, không lượng tử, độ phân giải mặc định (paper không công bố cấu hình)",
    },
    "qwen2vl7b_b1cfg": {
        "model": {"backbone": "qwen2_vl", "model_id": QWEN2VL7B, "torch_dtype": "bfloat16",
                  "min_pixels": 200704, "max_pixels": 401408},
        "quantization": None,                                      # None = keep B1's 4-bit NF4
        "why": "đúng cấu hình B1 (4-bit NF4, 512 token, cùng prompt) -> ablation backbone 3B vs 7B",
    },
}


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    print(msg, flush=True)


def _write_json(path: str, obj: Any, indent: Optional[int] = None) -> None:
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
# Config + model
# --------------------------------------------------------------------------- #
def load_config(path: str, mode: Optional[str] = None, check: bool = True) -> Dict[str, Any]:
    """Read the config; check that it is the W05 canonical version; optionally override prompting.mode."""
    import yaml
    with open(path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    if check:
        m = cfg["model"]
        for k, v in CANONICAL.items():
            if m.get(k) != v:
                raise ValueError(f"Config {k}={m.get(k)} differs from the W07 canonical version ({v}) -> git pull?")
        q = cfg.get("quantization", {})
        for k, v in CANONICAL_QUANT.items():
            if q.get(k) != v:
                raise ValueError(f"Config quantization.{k}={q.get(k)} differs from the W07 canonical version ({v}) -> git pull?")
    if mode:
        cfg["prompting"]["mode"] = mode
    return cfg


def apply_variant(cfg: Dict[str, Any], variant: Optional[str]) -> Dict[str, Any]:
    """Override the backbone according to MODEL_VARIANTS. variant=None -> returns cfg UNCHANGED (B1/B2 signatures do not change)."""
    if variant is None:
        return cfg
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"--variant must be one of {list(MODEL_VARIANTS)}")
    v = MODEL_VARIANTS[variant]
    cfg = copy.deepcopy(cfg)
    cfg["model"].update(copy.deepcopy(v["model"]))
    cfg["model"]["variant"] = variant
    if v["quantization"] is not None:
        cfg["quantization"] = copy.deepcopy(v["quantization"])
    return cfg


def model_load_plan(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Pure part (no torch needed) of load_model: model class choice, quantised or not, processor parameters."""
    m, q = cfg["model"], cfg.get("quantization", {}) or {}
    classes = {"qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration", "qwen2_vl": "Qwen2VLForConditionalGeneration"}
    backbone = m.get("backbone", "qwen2_5_vl")
    if backbone not in classes:
        raise ValueError(f"backbone '{backbone}' not supported yet (available: {list(classes)})")
    quant = None
    if q.get("load_in_4bit"):
        quant = {k: q[k] for k in ("load_in_4bit", "bnb_4bit_quant_type",
                                   "bnb_4bit_use_double_quant", "bnb_4bit_compute_dtype")}
    return {"model_class": classes[backbone], "model_id": m["model_id"], "torch_dtype": m["torch_dtype"],
            "quant": quant,
            "processor_kwargs": {k: m[k] for k in ("min_pixels", "max_pixels") if m.get(k) is not None}}


def load_model(cfg: Dict[str, Any]):
    """Load the model (4-bit if enabled in the config) + processor exactly as the config/variant specifies."""
    import torch
    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig
    plan = model_load_plan(cfg)
    kw = {"device_map": "auto", "torch_dtype": getattr(torch, plan["torch_dtype"])}
    if plan["quant"]:
        q = plan["quant"]
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=q["load_in_4bit"],
            bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
        )
    model = getattr(transformers, plan["model_class"]).from_pretrained(plan["model_id"], **kw)
    processor = AutoProcessor.from_pretrained(plan["model_id"], **plan["processor_kwargs"])
    return model, processor


def downscale_image(image_path: str, max_pixels: int, out_dir: str) -> Dict[str, Any]:
    """Downscale the image (aspect ratio kept) so that w*h <= max_pixels; save as PNG (no further lossy compression). Returns path + size."""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    scale = min(1.0, (max_pixels / float(w * h)) ** 0.5)
    nw, nh = max(28, int(w * scale)), max(28, int(h * scale))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(image_path))[0] + f"_max{max_pixels}.png")
    img.resize((nw, nh), Image.BICUBIC).save(out)
    return {"path": out, "orig_size": [w, h], "new_size": [nw, nh]}


def _oom_types():
    try:
        import torch
        return (torch.cuda.OutOfMemoryError,)
    except Exception:
        return ()


def with_oom_fallback(generate_fn: Callable, max_pixels: int, log_path: str,
                      oom_types: Optional[tuple] = None, tmp_dir: str = "/tmp/oom_fallback") -> Callable:
    """
    Wrap generate_fn: if ONE image overflows VRAM (Qwen2-VL's default resolution is very high),
    downscale that image to <= max_pixels, regenerate, and RECORD the event in log_path (reported, not hidden).
    Images that do not overflow VRAM -> keep the default resolution.
    """
    types = oom_types if oom_types is not None else _oom_types()

    def wrapped(model, processor, image_path, prompt_text, max_new_tokens=32):
        try:
            return generate_fn(model, processor, image_path, prompt_text, max_new_tokens=max_new_tokens)
        except types:
            pass
        # Leave the except block before cleaning up: the traceback of the failed attempt still holds large tensors, release them before regenerating
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        small = downscale_image(image_path, max_pixels, tmp_dir)
        ans = generate_fn(model, processor, small["path"], prompt_text, max_new_tokens=max_new_tokens)
        events = []
        if os.path.exists(log_path):
            with open(log_path, encoding="utf-8") as fp:
                events = json.load(fp)
        events.append({"image": os.path.basename(image_path), "orig_size": small["orig_size"],
                       "new_size": small["new_size"], "max_pixels": max_pixels})
        _write_json(log_path, events, indent=2)
        _log(f"  ⚠ VRAM overflow on {os.path.basename(image_path)} {small['orig_size']} -> rerunning at {small['new_size']}")
        return ans
    return wrapped


def select_few_shot_examples(train: List[Dict[str, Any]], k: int, seed: int = 42) -> List[Dict[str, str]]:
    """
    Choose k (question, answer) examples from TRAIN, deterministic by seed:
    group by question_type (names sorted), shuffle each group with the seed, then take from the groups in turn
    (round-robin) -> ViVQA covers color/location/number/object; ViTextVQA (a single type) = random.
    Samples without an answer are skipped; the answer is answers[0], as in QLoRA training (the dataset's answer format).
    """
    import random
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in train:
        a = (r.get("answers") or [""])[0].strip()
        q = str(r.get("question", "")).strip()
        if a and q:
            groups.setdefault(str(r.get("question_type", "unknown")), []).append({"question": q, "answer": a})
    rng = random.Random(seed)
    order = sorted(groups)
    for t in order:
        rng.shuffle(groups[t])
    out: List[Dict[str, str]] = []
    i = 0
    while len(out) < k and any(groups[t] for t in order):
        t = order[i % len(order)]
        if groups[t]:
            out.append(groups[t].pop())
        i += 1
    if len(out) < k:
        raise ValueError(f"train has only {len(out)} valid samples, {k} needed")
    return out


# --------------------------------------------------------------------------- #
# Image
# --------------------------------------------------------------------------- #
def sync_images(src: str, dst: str, label: str = "") -> str:
    """
    Copy images src -> dst, copying ONLY the missing files; each file is written to a temp name then renamed (no partial files left).
    W07: the old version skipped the copy entirely if dst already existed -> a half-copied folder (Colab disconnected)
    silently lost images. Now file names are always compared with the source, so a re-run fills in everything.
    """
    names = sorted(n for n in os.listdir(src) if not n.startswith("."))
    os.makedirs(dst, exist_ok=True)
    have = {n for n in os.listdir(dst) if not n.startswith(".")}
    missing = [n for n in names if n not in have]
    if missing:
        t0 = time.time()
        for n in missing:
            tmp = os.path.join(dst, f".{n}.part")
            shutil.copyfile(os.path.join(src, n), tmp)
            os.replace(tmp, os.path.join(dst, n))
        _log(f"  copied {len(missing)} {label} images to {dst} ({len(names) - len(missing)} already present) "
             f"in {time.time() - t0:.0f}s")
    else:
        _log(f"  [exists] all {len(names)} {label} images in {dst}")
    return dst


def prepare_images(dataset: str, drive_root: str) -> str:
    """Copy the images to the Colab disk (/content) for speed; returns the image folder."""
    if dataset == "vivqa":
        return sync_images(os.path.join(drive_root, "data/vivqa/images"), "/content/vivqa_images", "ViVQA")
    if dataset == "vitextvqa_official":
        from src.data.prepare_vitextvqa import ensure_images
        info = ensure_images(zip_dir=os.path.join(drive_root, "data/vitextvqa_official"),
                             images_dir="/content/vitextvqa_images")
        return info["image_root"]
    raise ValueError(f"unsupported dataset: {dataset}")


# --------------------------------------------------------------------------- #
# Run signature: prevents "resuming" old batches from another configuration (e.g. W05 fp16) into a new run
# --------------------------------------------------------------------------- #
SIGNATURE_FILE = "run_signature.json"


def adapter_fingerprint(adapter_dir: str) -> Dict[str, Any]:
    """Identify a LoRA adapter by content (sha256 of weights + config), not by path."""
    w = os.path.join(adapter_dir, "adapter_model.safetensors")
    c = os.path.join(adapter_dir, "adapter_config.json")
    if not (os.path.isfile(w) and os.path.isfile(c)):
        raise FileNotFoundError(f"{adapter_dir} is missing adapter_model.safetensors / adapter_config.json")
    return {"weights_sha256": _sha256(w), "config_sha256": _sha256(c),
            "weights_mb": round(os.path.getsize(w) / 1e6, 2)}


def run_signature(cfg: Dict[str, Any], data_sha256: str, limit: Optional[int], chunk: int,
                  adapter: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fingerprint of everything that affects the predictions. Different signature = different run.

    adapter=None (zero-shot) -> the payload is KEPT EXACTLY as in W07 B1, so the B1 signature does not change.
    """
    c = copy.deepcopy(cfg)
    c.get("run", {}).pop("name", None)
    c.get("data", {}).pop("test_path", None)        # absolute paths vary by machine; the content already has a sha256
    payload = {"model": c.get("model"), "quantization": c.get("quantization"),
               "prompting": c.get("prompting"), "eval": c.get("eval"),
               "data_sha256": data_sha256, "limit": limit, "chunk": chunk}
    if adapter is not None:
        payload["adapter"] = {k: adapter[k] for k in ("weights_sha256", "config_sha256")}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {"sha256": digest, **payload}


def check_or_write_signature(out_dir: str, sig: Dict[str, Any]) -> None:
    """
    First time: write the signature. Later: it must match.
    An OLD run folder that has batches but no signature (runs before W07) -> blocked, because it cannot be shown
    that those batches used the same configuration (e.g. W05 batches ran in fp16, the current config is bf16).
    """
    path = os.path.join(out_dir, SIGNATURE_FILE)
    chunk_dir = os.path.join(out_dir, "chunks")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fp:
            if json.load(fp).get("sha256") != sig["sha256"]:
                raise ValueError(f"{path} differs from the current configuration/data -> use a new run_name")
        return
    if os.path.isdir(chunk_dir) and os.listdir(chunk_dir):
        raise ValueError(f"{out_dir} already has batches but no {SIGNATURE_FILE} (run from before W07) "
                         f"-> CANNOT be continued; use a new run_name")
    _write_json(path, sig, indent=2)


# --------------------------------------------------------------------------- #
# Batched run + merge
# --------------------------------------------------------------------------- #
def run_chunks(samples: List[Dict[str, Any]], cfg: Dict[str, Any], out_dir: str, chunk: int,
               model, processor, generate_fn: Callable = generate_answer) -> int:
    """Run batch by batch, skipping batches already done (and checking that the old batch ids match the current data)."""
    chunk_dir = os.path.join(out_dir, "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    n_chunks = (len(samples) + chunk - 1) // chunk
    for k in range(n_chunks):
        part = samples[k * chunk:(k + 1) * chunk]
        ids = [s["question_id"] for s in part]
        path = os.path.join(chunk_dir, f"chunk_{k:02d}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fp:
                old_ids = [r["question_id"] for r in json.load(fp)["predictions"]]
            if old_ids != ids:
                raise ValueError(f"{path} does not match the current data (data/chunk changed?) "
                                 f"-> use a new run_name or delete the chunks folder")
            _log(f"[batch {k + 1}/{n_chunks}] already present -> skipped")
            continue
        res = run_evaluation(model, processor, part, cfg, generate_fn=generate_fn, verbose_every=100)
        _write_json(path, {"predictions": res["predictions"],
                           "inference_time_sec": res["meta"]["inference_time_sec"],
                           "gpu": res["meta"]["hardware"]["gpu"]})
        _log(f"[batch {k + 1}/{n_chunks}] done {len(part)} samples | "
             f"{res['meta']['inference_time_sec']:.0f}s | batch EM = {res['metrics']['exact_match']:.3f}")
    return n_chunks


def merge_and_report(samples: List[Dict[str, Any]], cfg: Dict[str, Any], out_dir: str,
                     n_chunks: int, extra_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Merge the batches, check completeness + no duplicates, compute whole-set metrics, write metrics/predictions."""
    records, total_time, gpus = [], 0.0, set()
    for k in range(n_chunks):
        with open(os.path.join(out_dir, "chunks", f"chunk_{k:02d}.json"), encoding="utf-8") as fp:
            d = json.load(fp)
        records += d["predictions"]
        total_time += d["inference_time_sec"]
        gpus.add(d["gpu"])
    if [r["question_id"] for r in records] != [s["question_id"] for s in samples]:
        raise ValueError("Merged predictions do not match the sample list (missing/extra/wrong order)")

    metrics = evaluate_predictions(
        [r["prediction"] for r in records], [r["answers"] for r in records],
        metric_names=list(cfg["eval"]["primary_metrics"]) + list(cfg["eval"].get("secondary_metrics", [])),
        anls_threshold=cfg["eval"]["anls_threshold"],
        question_types=[r["question_type"] for r in records])
    m, q = cfg["model"], cfg["quantization"]
    meta = {
        "run_name": cfg["run"]["name"],
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "num_samples": len(records),
        "question_type_counts": dict(Counter(r["question_type"] for r in records)),
        "prompting_mode": cfg["prompting"]["mode"],
        "decoding": "greedy (do_sample=False)",
        "max_new_tokens": cfg["prompting"].get("max_new_tokens", 32),
        "model_id": m["model_id"],
        "backbone": m.get("backbone", "qwen2_5_vl"),
        "variant": m.get("variant"),
        "quantization": {"4bit": q.get("load_in_4bit"), "type": q.get("bnb_4bit_quant_type"),
                         "double_quant": q.get("bnb_4bit_use_double_quant"),
                         "compute_dtype": q.get("bnb_4bit_compute_dtype")},
        "torch_dtype": m.get("torch_dtype"),
        "min_pixels": m.get("min_pixels"), "max_pixels": m.get("max_pixels"),
        "seed": cfg["run"]["seed"],
        "git_commit": git_commit(),
        "config_file": "configs/qwen_lora.yaml",
        "hardware": {"gpus_seen": sorted(gpus), "platform": platform.platform()},
        "inference_time_sec": round(total_time, 1),
        "sec_per_sample": round(total_time / max(len(records), 1), 3),
        **extra_meta,
    }
    try:
        import torch, transformers
        meta["versions"] = {"transformers": transformers.__version__, "torch": torch.__version__}
    except Exception:
        meta["versions"] = "unavailable"
    _write_json(os.path.join(out_dir, "metrics.json"), {"metrics": metrics, "meta": meta}, indent=2)
    _write_json(os.path.join(out_dir, "predictions.json"), records, indent=2)
    return {"metrics": metrics, "meta": meta}


def run(dataset: str, run_name: str, drive_root: str = DEFAULT_DRIVE_ROOT,
        data_file: Optional[str] = None, out_root: Optional[str] = None,
        config: str = os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"), mode: Optional[str] = None,
        chunk: int = 500, image_dir: Optional[str] = None, limit: Optional[int] = None,
        adapter: Optional[str] = None, variant: Optional[str] = None,
        few_shot_k: Optional[int] = None, few_shot_seed: int = 42, train_file: Optional[str] = None,
        ocr_backend: Optional[str] = None, ocr_cache: Optional[str] = None,
        ocr_template: str = OCR_DEFAULTS["template"], ocr_max_chars: Optional[int] = OCR_DEFAULTS["max_chars"],
        ocr_min_conf: float = OCR_DEFAULTS["min_conf"],
        model=None, processor=None, generate_fn: Callable = generate_answer,
        check_config: bool = True) -> Dict[str, Any]:
    """The whole procedure. model/processor/generate_fn can be passed in for offline testing."""
    if dataset not in DATASETS:
        raise ValueError(f"--dataset must be one of {list(DATASETS)}")
    if variant and adapter:
        raise ValueError("--adapter (trained on Qwen2.5-VL-3B) cannot be used with --variant (different backbone)")
    data_file = data_file or os.path.join(drive_root, DATASETS[dataset]["data_rel"])
    out_dir = os.path.join(out_root or os.path.join(drive_root, "experiments"), run_name)
    cfg = copy.deepcopy(load_config(config, mode=mode, check=check_config))   # the base config must be the frozen version
    cfg = apply_variant(cfg, variant)                                            # and only then override explicitly
    use_ocr = cfg["prompting"]["mode"] in OCR_MODES
    if (ocr_backend or ocr_cache) and not use_ocr:
        raise ValueError("--ocr_backend/--ocr_cache can only be used with --mode ocr (avoids believing OCR is on when it is not)")
    if use_ocr and not (ocr_backend or ocr_cache):
        raise ValueError("--mode ocr requires --ocr_backend (e.g. paddleocr) or --ocr_cache")
    if use_ocr and few_shot_k:
        raise ValueError("--few_shot_k and --mode ocr are two separate ablations and cannot be combined")
    if few_shot_k:
        # examples live in cfg["prompting"] -> automatically part of run_signature; zero-shot has no such key -> B1/B2 signatures unchanged
        train_file = train_file or os.path.join(drive_root, DATASETS[dataset]["train_rel"])
        train = load_vivqa(train_file, image_dir="")
        cfg["prompting"]["mode"] = "few_shot"
        cfg["prompting"]["few_shot_examples"] = select_few_shot_examples(train, few_shot_k, few_shot_seed)
        cfg["prompting"]["few_shot"] = {"k": few_shot_k, "seed": few_shot_seed, "train_sha256": _sha256(train_file),
                                        "selection": "round-robin theo question_type, xáo bằng seed; answers[0]"}
    cfg["run"]["name"] = run_name
    cfg.setdefault("data", {})                     # run_evaluation writes meta from this section
    cfg["data"]["dataset_name"] = dataset
    cfg["data"]["test_path"] = data_file

    _log(f"== {run_name} | dataset={dataset} | mode={cfg['prompting']['mode']} | model={cfg['model']['model_id']}"
         + (f" | variant={variant}" if variant else ""))
    if few_shot_k:
        _log(f"   few-shot k={few_shot_k} seed={few_shot_seed}:")
        for e in cfg["prompting"]["few_shot_examples"]:
            _log(f"     Q: {e['question']}  ->  {e['answer']}")
    _log(f"   data: {data_file}")
    _log(f"   out : {out_dir}")
    image_dir = image_dir or prepare_images(dataset, drive_root)
    samples = load_vivqa(data_file, image_dir=image_dir, max_samples=limit)
    missing = [s["image_path"] for s in samples if not os.path.exists(s["image_path"])]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    _log(f"   {len(samples)} samples, all images present")
    ocr_stats = None
    if use_ocr:
        # Attach OCR BEFORE computing the signature: OCR settings live in cfg["prompting"]["ocr"] -> part of the signature
        ocr_path = ocr_cache or default_cache_path(drive_root, dataset, ocr_backend)
        ocr_stats = setup_ocr_prompting(cfg, samples, ocr_path, template=ocr_template,
                                        max_chars=ocr_max_chars, min_conf=ocr_min_conf)
        _log(f"   OCR: {ocr_path} | {cfg['prompting']['ocr']['backend']} | template {ocr_template} | "
             f"max_chars {ocr_max_chars} | min_conf {ocr_min_conf}")
        _log(f"        {ocr_stats['pct_samples_with_text']}% samples with text | mean {ocr_stats['mean_chars']} chars | "
             f"{ocr_stats['pct_samples_truncated']}% truncated")
    data_sha = _sha256(data_file)
    ad_info = None
    if adapter:
        ad_info = {"path": adapter, **adapter_fingerprint(adapter)}
        _log(f"   adapter: {adapter} ({ad_info['weights_mb']} MB, sha256 {ad_info['weights_sha256'][:12]}…)")
    check_or_write_signature(out_dir, run_signature(cfg, data_sha, limit, chunk, adapter=ad_info))

    real_model = model is None
    if model is None:
        _log("   loading model...")
        model, processor = load_model(cfg)
        if adapter:
            # Same 4-bit base model as B1, only the trained LoRA is ADDED -> differs from B1 by exactly one variable
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            model.eval()
            _log("   LoRA adapter attached (PEFT, inference only)")
    oom_log = os.path.join(out_dir, "oom_fallbacks.json")
    if cfg["model"].get("oom_fallback_max_pixels"):
        generate_fn = with_oom_fallback(generate_fn, cfg["model"]["oom_fallback_max_pixels"], oom_log,
                                        oom_types=None if real_model else (MemoryError,))
    if real_model:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    n_chunks = run_chunks(samples, cfg, out_dir, chunk, model, processor, generate_fn)
    extra: Dict[str, Any] = {}
    if real_model:
        import torch
        if torch.cuda.is_available():
            extra["peak_vram_gb_this_session"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if variant:
        events = json.load(open(oom_log, encoding="utf-8")) if os.path.exists(oom_log) else []
        extra["variant_why"] = MODEL_VARIANTS[variant]["why"]
        extra["oom_fallback_images"] = sorted({e["image"] for e in events})
    result = merge_and_report(samples, cfg, out_dir, n_chunks, extra_meta={**extra,
        "dataset": dataset,
        "data_file": os.path.relpath(data_file, drive_root) if data_file.startswith(drive_root) else data_file,
        "data_file_sha256": data_sha,
        "limit": limit, "chunk_size": chunk,
        "adapter": ad_info,
        "few_shot": ({**cfg["prompting"]["few_shot"], "examples": cfg["prompting"]["few_shot_examples"]}
                     if few_shot_k else None),
        "ocr": ({**cfg["prompting"]["ocr"], "stats": ocr_stats} if use_ocr else None),
    })
    mt = result["metrics"]
    f1_txt = f" | token-F1 (phụ)={mt['token_f1']:.4f}" if "token_f1" in mt else ""
    _log(f"== RESULT: EM={mt['exact_match']:.4f} | VQA-Acc={mt['vqa_accuracy']:.4f} | "
         f"ANLS={mt['anls']:.4f}{f1_txt} | {result['meta']['inference_time_sec']}s")
    _log(f"   saved -> {out_dir}")
    return result


# --------------------------------------------------------------------------- #
# Offline tests
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "img")
        os.makedirs(img)
        recs = []
        for i in range(7):
            open(os.path.join(img, f"{i}.jpg"), "wb").close()
            recs.append({"question_id": f"test_{i}", "question": f"câu {i}?", "answers": ["đỏ" if i % 2 else "hai"],
                         "image": f"{i}.jpg", "question_type": "unknown"})
        data = os.path.join(td, "data.json")
        _write_json(data, recs)
        cfg_path = os.path.join(td, "cfg.yaml")
        with open(cfg_path, "w", encoding="utf-8") as fp:
            fp.write("run: {name: x, seed: 42}\n"
                     "model: {model_id: fake, torch_dtype: bfloat16, min_pixels: 200704, max_pixels: 401408}\n"
                     "quantization: {enabled: true, load_in_4bit: true, bnb_4bit_quant_type: nf4, "
                     "bnb_4bit_use_double_quant: true, bnb_4bit_compute_dtype: bfloat16}\n"
                     "prompting: {mode: zero_shot, max_new_tokens: 32}\n"
                     "eval: {primary_metrics: [exact_match, vqa_accuracy, anls], secondary_metrics: [token_f1], anls_threshold: 0.5}\n")

        calls = []
        def fake_gen(model, processor, image_path, prompt_text, max_new_tokens=32):
            calls.append(image_path)
            i = int(os.path.basename(image_path).split(".")[0])
            return "Màu đỏ" if i % 2 else "2"          # all correct after normalisation

        common = dict(dataset="vivqa", run_name="t", drive_root=td, data_file=data,
                      out_root=os.path.join(td, "exp"), config=cfg_path, chunk=3, image_dir=img,
                      model="fake", processor="fake", generate_fn=fake_gen)
        r1 = run(**common)
        assert r1["meta"]["num_samples"] == 7 and abs(r1["metrics"]["exact_match"] - 1.0) < 1e-9
        assert abs(r1["metrics"]["token_f1"] - 1.0) < 1e-9, "token_f1 (secondary metric) must be computed"
        assert len(calls) == 7 and r1["meta"]["data_file_sha256"] == _sha256(data)

        # resume: re-run -> the model is not called again
        calls.clear()
        run(**common)
        assert calls == [], "resume must skip the batches already present"

        # one batch lost -> only that batch is re-run
        os.remove(os.path.join(td, "exp", "t", "chunks", "chunk_01.json"))
        calls.clear()
        run(**common)
        assert len(calls) == 3

        # data changed with the same run_name -> must raise an error, results are never mixed
        recs[0]["question_id"] = "test_X"
        _write_json(data, recs)
        try:
            run(**common)
            raise AssertionError("old batch inconsistent with the data not detected")
        except ValueError as exc:   # the signature (sha256 of the data) blocks first; the batch-id check is the second layer
            assert "differs from the current configuration/data" in str(exc) or "does not match" in str(exc), exc

        # CONFIGURATION changed (e.g. prompt) with the same run_name -> signature mismatch -> blocked
        recs[0]["question_id"] = "test_0"
        _write_json(data, recs)
        try:
            run(**{**common, "mode": "prompt_optimized"})
            raise AssertionError("continuing with a different configuration not detected")
        except ValueError as exc:
            assert "signature" in str(exc) or "differs from the current configuration" in str(exc), exc

        # old run folder (before W07): has batches but no signature -> blocked
        legacy = os.path.join(td, "exp", "legacy", "chunks")
        os.makedirs(legacy)
        _write_json(os.path.join(legacy, "chunk_00.json"), {"predictions": []})
        try:
            run(**{**common, "run_name": "legacy"})
            raise AssertionError("old run folder without a signature not blocked")
        except ValueError as exc:
            assert "but no" in str(exc), exc

        # config differs from the standard -> blocked
        bad = cfg_path.replace("cfg.yaml", "bad.yaml")
        with open(cfg_path, encoding="utf-8") as fp:
            open(bad, "w", encoding="utf-8").write(fp.read().replace("401408", "1003520"))
        try:
            load_config(bad)
            raise AssertionError("wrong config not blocked")
        except ValueError:
            pass

        # the old W05 dtype (float16) -> must be blocked, even when only the quantisation part is wrong
        for old, new in [("torch_dtype: bfloat16", "torch_dtype: float16"),
                         ("bnb_4bit_compute_dtype: bfloat16", "bnb_4bit_compute_dtype: float16")]:
            bad2 = cfg_path.replace("cfg.yaml", "bad2.yaml")
            with open(cfg_path, encoding="utf-8") as fp:
                open(bad2, "w", encoding="utf-8").write(fp.read().replace(old, new))
            try:
                load_config(bad2)
                raise AssertionError(f"wrong config not blocked ({new})")
            except ValueError:
                pass
    # adapter: the zero-shot signature stays as in W07 B1; with an adapter -> a different signature; missing file -> error
    import tempfile as _tf
    base_cfg = {"run": {"name": "x"}, "model": {"m": 1}, "quantization": {"q": 1},
                "prompting": {"mode": "zero_shot"}, "eval": {"e": 1}}
    s0 = run_signature(base_cfg, "sha", None, 500)
    assert "adapter" not in s0 and s0 == run_signature(base_cfg, "sha", None, 500, adapter=None)
    with _tf.TemporaryDirectory() as ad:
        try:
            adapter_fingerprint(ad)
            raise AssertionError("missing adapter not reported")
        except FileNotFoundError:
            pass
        open(os.path.join(ad, "adapter_model.safetensors"), "wb").write(b"w1")
        open(os.path.join(ad, "adapter_config.json"), "w").write("{}")
        f1 = adapter_fingerprint(ad)
        s1 = run_signature(base_cfg, "sha", None, 500, adapter={"path": "/x", **f1})
        open(os.path.join(ad, "adapter_model.safetensors"), "wb").write(b"w2")
        s2 = run_signature(base_cfg, "sha", None, 500, adapter={"path": "/y", **adapter_fingerprint(ad)})
        assert s1["sha256"] != s0["sha256"] and s1["sha256"] != s2["sha256"], "the adapter must change the signature"
    _log("adapter signature OK")
    # sync_images: half-copied target folder (missing files + junk .part files) -> a re-run must fill in everything with the right content
    with _tf.TemporaryDirectory() as root:
        src, dst = os.path.join(root, "src"), os.path.join(root, "dst")
        os.makedirs(src); os.makedirs(dst)
        for i in range(5):
            open(os.path.join(src, f"{i}.jpg"), "w").write(f"img{i}")
        open(os.path.join(dst, "0.jpg"), "w").write("img0")
        open(os.path.join(dst, ".3.jpg.part"), "w").write("junk")
        sync_images(src, dst, "test")
        got = sorted(n for n in os.listdir(dst) if not n.startswith("."))
        assert got == [f"{i}.jpg" for i in range(5)], got
        assert open(os.path.join(dst, "4.jpg")).read() == "img4"
        sync_images(src, dst, "test")      # 2nd time: nothing copied
    _log("sync_images OK")
    _selftest_variants()
    _selftest_few_shot()
    _selftest_ocr()
    _log("SELFTEST OK")


def _selftest_ocr() -> None:
    """W08 OCR: the prompt differs from zero-shot by exactly 1 line; own signature that changes with the settings; image without OCR = error."""
    import tempfile
    from src.data.ocr import MockOCREngine, build_ocr_cache, images_of, load_ocr_cache, save_ocr_cache
    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "img")
        os.makedirs(img)
        recs = []
        for i in range(4):
            open(os.path.join(img, f"{i}.jpg"), "wb").close()
            recs.append({"question_id": f"t{i}", "question": f"hỏi {i}?", "answers": ["ok"],
                         "image": f"{i}.jpg", "question_type": "unknown"})
        data = os.path.join(td, "test.json")
        _write_json(data, recs)
        cache = os.path.join(td, "data/vitextvqa_official/ocr/mock.json")
        build_ocr_cache(images_of([data], img), MockOCREngine(), cache)
        cfgp = os.path.join(td, "cfg.yaml")
        with open(cfgp, "w", encoding="utf-8") as fp:
            fp.write("run: {name: x, seed: 42}\n"
                     "model: {model_id: fake, torch_dtype: bfloat16, min_pixels: 200704, max_pixels: 401408}\n"
                     "quantization: {enabled: true, load_in_4bit: true, bnb_4bit_quant_type: nf4, "
                     "bnb_4bit_use_double_quant: true, bnb_4bit_compute_dtype: bfloat16}\n"
                     "prompting: {mode: zero_shot, max_new_tokens: 32}\n"
                     "eval: {primary_metrics: [exact_match, vqa_accuracy, anls], secondary_metrics: [token_f1], anls_threshold: 0.5}\n")
        prompts = []

        def fake_gen(model, processor, image_path, prompt_text, max_new_tokens=32):
            prompts.append(prompt_text)
            return "ok"

        common = dict(dataset="vitextvqa_official", drive_root=td, data_file=data, out_root=os.path.join(td, "exp"),
                      config=cfgp, chunk=3, image_dir=img, model="fake", processor="fake", generate_fn=fake_gen)
        r0 = run(**common, run_name="zs")
        zs_prompt = prompts[0]
        assert zs_prompt == "Câu hỏi: hỏi 0?" and r0["meta"]["ocr"] is None
        prompts.clear()
        r = run(**common, run_name="ocr", mode="ocr", ocr_backend="mock")     # default cache path
        assert prompts[0] == "Văn bản đọc được trong ảnh: MOCK 0.jpg | dòng hai\n" + zs_prompt, prompts[0]
        assert r["meta"]["prompting_mode"] == "ocr" and r["meta"]["ocr"]["backend"] == "mock"
        assert r["meta"]["ocr"]["stats"]["n_images"] == 4 and r["meta"]["ocr"]["template"] == "v1"
        sig = lambda n: json.load(open(os.path.join(td, "exp", n, SIGNATURE_FILE), encoding="utf-8"))
        assert sig("zs")["sha256"] != sig("ocr")["sha256"] and "ocr" not in sig("zs")["prompting"]
        # confidence threshold changed with the same run_name -> signature mismatch -> blocked; in a new run low-conf lines are filtered
        try:
            run(**common, run_name="ocr", mode="ocr", ocr_backend="mock", ocr_min_conf=0.5)
            raise AssertionError("changing the OCR settings not blocked")
        except ValueError:
            pass
        prompts.clear()
        run(**common, run_name="ocr_c05", mode="ocr", ocr_backend="mock", ocr_min_conf=0.5)
        assert prompts[0] == "Văn bản đọc được trong ảnh: MOCK 0.jpg\n" + zs_prompt, prompts[0]
        # resuming an OCR run: the model is not called again; extra images in the cache do NOT change the signature
        c = load_ocr_cache(cache)
        c["images"]["99.jpg"] = {"lines": [{"text": "z", "conf": 1.0}]}
        save_ocr_cache(c, cache)
        prompts.clear()
        run(**common, run_name="ocr", mode="ocr", ocr_backend="mock")
        assert prompts == []
        # wrong usage -> clear error
        for bad in [dict(mode="ocr"), dict(ocr_backend="mock"), dict(mode="ocr", ocr_backend="mock", few_shot_k=2)]:
            try:
                run(**common, run_name="bad", **bad)
                raise AssertionError(f"{bad} not blocked")
            except ValueError:
                pass
        c["images"].pop("2.jpg")
        save_ocr_cache(c, cache)
        try:
            run(**common, run_name="ocr_missing", mode="ocr", ocr_backend="mock")
            raise AssertionError("image without OCR not blocked")
        except KeyError:
            pass
    _log("ocr OK")


def _selftest_few_shot() -> None:
    """Few-shot control: deterministic example selection + balanced across question types; prompt with examples; own signature; meta records the examples."""
    import tempfile
    from PIL import Image
    train = [{"question": f"màu {i}?", "answers": [f"đỏ{i}"], "question_type": "color"} for i in range(20)] + \
            [{"question": f"mấy {i}?", "answers": [str(i)], "question_type": "number"} for i in range(20)] + \
            [{"question": f"ở đâu {i}?", "answers": [f"bếp{i}"], "question_type": "location"} for i in range(3)] + \
            [{"question": "rỗng?", "answers": [""], "question_type": "location"}]
    e1, e2 = select_few_shot_examples(train, 5, 42), select_few_shot_examples(train, 5, 42)
    assert e1 == e2 and len(e1) == 5, "must be deterministic"
    assert e1 != select_few_shot_examples(train, 5, 7), "different seed -> different examples"
    kinds = [x["question"].split()[0] for x in e1]
    assert {"màu", "mấy", "ở"} <= set(kinds), kinds          # all 3 question types present
    assert all(x["answer"] for x in e1)
    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "img")
        os.makedirs(img)
        recs = []
        for i in range(3):
            Image.new("RGB", (32, 32)).save(os.path.join(img, f"{i}.jpg"))
            recs.append({"question_id": f"t{i}", "question": f"hỏi {i}?", "answers": ["ok"],
                         "image": f"{i}.jpg", "question_type": "color"})
        data, trainf = os.path.join(td, "test.json"), os.path.join(td, "train.json")
        _write_json(data, recs)
        _write_json(trainf, train)
        cfgp = os.path.join(td, "cfg.yaml")
        with open(cfgp, "w", encoding="utf-8") as fp:
            fp.write("run: {name: x, seed: 42}\n"
                     "model: {model_id: fake, torch_dtype: bfloat16, min_pixels: 200704, max_pixels: 401408}\n"
                     "quantization: {enabled: true, load_in_4bit: true, bnb_4bit_quant_type: nf4, "
                     "bnb_4bit_use_double_quant: true, bnb_4bit_compute_dtype: bfloat16}\n"
                     "prompting: {mode: zero_shot, max_new_tokens: 32}\n"
                     "eval: {primary_metrics: [exact_match, vqa_accuracy, anls], secondary_metrics: [token_f1], anls_threshold: 0.5}\n")
        prompts = []

        def fake_gen(model, processor, image_path, prompt_text, max_new_tokens=32):
            prompts.append(prompt_text)
            return "ok"

        common = dict(dataset="vivqa", drive_root=td, data_file=data, out_root=os.path.join(td, "exp"),
                      config=cfgp, chunk=2, image_dir=img, model="fake", processor="fake", generate_fn=fake_gen)
        r0 = run(**common, run_name="zs")
        assert prompts[0] == "Câu hỏi: hỏi 0?" and r0["meta"]["few_shot"] is None
        prompts.clear()
        r = run(**common, run_name="fs", few_shot_k=5, train_file=trainf)
        assert r["meta"]["prompting_mode"] == "few_shot" and len(r["meta"]["few_shot"]["examples"]) == 5
        assert prompts[0].count("Trả lời:") == 6 and prompts[0].endswith("Câu hỏi: hỏi 0?\nTrả lời:"), prompts[0]
        sz = json.load(open(os.path.join(td, "exp", "zs", SIGNATURE_FILE), encoding="utf-8"))["sha256"]
        sf = json.load(open(os.path.join(td, "exp", "fs", SIGNATURE_FILE), encoding="utf-8"))
        assert sz != sf["sha256"] and sf["prompting"]["few_shot_examples"] == e1
        try:                                       # same folder, seed changed -> different examples -> signature mismatch -> blocked
            run(**common, run_name="fs", few_shot_k=5, few_shot_seed=7, train_file=trainf)
            raise AssertionError("changing the few-shot examples not blocked")
        except ValueError:
            pass
    _log("few-shot OK")


def _selftest_variants() -> None:
    """W07 R1: backbone variants + VRAM-overflow fallback + saved B1/B2 signatures unchanged."""
    import tempfile
    import yaml
    base = yaml.safe_load("run: {name: x, seed: 42}\n"
                          "model: {backbone: qwen2_5_vl, model_id: Qwen/Qwen2.5-VL-3B-Instruct, torch_dtype: bfloat16, "
                          "min_pixels: 200704, max_pixels: 401408}\n"
                          "quantization: {enabled: true, load_in_4bit: true, bnb_4bit_quant_type: nf4, "
                          "bnb_4bit_use_double_quant: true, bnb_4bit_compute_dtype: bfloat16}\n"
                          "prompting: {mode: zero_shot, max_new_tokens: 32}\n"
                          "eval: {primary_metrics: [exact_match], anls_threshold: 0.5}\n")
    # variant=None -> cfg untouched; loading plan = exactly B1 (Qwen2.5-VL, 4-bit, 512 tokens)
    assert apply_variant(base, None) is base
    p0 = model_load_plan(base)
    assert p0["model_class"] == "Qwen2_5_VLForConditionalGeneration" and p0["quant"]["bnb_4bit_quant_type"] == "nf4"
    assert p0["processor_kwargs"] == {"min_pixels": 200704, "max_pixels": 401408}
    # paper: Qwen2-VL, NO quantisation, default processor, with a fallback threshold
    cp = apply_variant(base, "qwen2vl7b_paper")
    pp = model_load_plan(cp)
    assert pp["model_class"] == "Qwen2VLForConditionalGeneration" and pp["model_id"] == QWEN2VL7B
    assert pp["quant"] is None and pp["processor_kwargs"] == {}, pp
    assert cp["model"]["oom_fallback_max_pixels"] == 1003520 and base["model"]["model_id"].endswith("3B-Instruct")
    # b1cfg: Qwen2-VL but with B1's 4-bit NF4 + 512 tokens
    cb = apply_variant(base, "qwen2vl7b_b1cfg")
    pb = model_load_plan(cb)
    assert pb["model_class"] == "Qwen2VLForConditionalGeneration" and pb["quant"] == p0["quant"]
    assert pb["processor_kwargs"] == p0["processor_kwargs"] and "oom_fallback_max_pixels" not in cb["model"]
    sigs = {run_signature(c, "sha", None, 500)["sha256"] for c in (base, cp, cb)}
    assert len(sigs) == 3, "each variant must have its own signature"
    try:
        apply_variant(base, "khong_co")
        raise AssertionError("unknown variant not blocked")
    except ValueError:
        pass
    # the signatures of W07 runs stored in the repo must be reproduced exactly from the current config (does not break B1/B2 resume)
    cfg_path = os.path.join(REPO_ROOT, "configs/qwen_lora.yaml")
    checked = 0
    for run_name in ("W07_B1_zeroshot_qwen25vl_vitextvqa_test2000_bf16_L4_seed42",
                     "W07_B2_eval_qlora_r16_ep1_vitextvqa_test2000_bf16_L4_seed42"):
        sp = os.path.join(REPO_ROOT, "experiments", run_name, SIGNATURE_FILE)
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as fp:
                saved = json.load(fp)
            cfg = load_config(cfg_path)
            assert run_signature(cfg, saved["data_sha256"], saved["limit"], saved["chunk"],
                                 adapter=saved.get("adapter"))["sha256"] == saved["sha256"], run_name
            checked += 1
    _log(f"variant OK (saved signatures match: {checked}/2)")

    # VRAM overflow fallback: an "overflowing" large image -> downscale, regenerate, log; small images unchanged
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        big, small = os.path.join(td, "big.jpg"), os.path.join(td, "small.jpg")
        Image.new("RGB", (4000, 3000)).save(big)
        Image.new("RGB", (640, 480)).save(small)
        seen = []

        def fake_gen(model, processor, image_path, prompt_text, max_new_tokens=32):
            w, h = Image.open(image_path).size
            seen.append((os.path.basename(image_path), w * h))
            if w * h > 2_000_000:
                raise MemoryError("simulate CUDA OOM")
            return "ok"

        log = os.path.join(td, "oom_fallbacks.json")
        g = with_oom_fallback(fake_gen, 1003520, log, oom_types=(MemoryError,), tmp_dir=os.path.join(td, "tmp"))
        assert g(None, None, small, "q") == "ok" and not os.path.exists(log)
        assert g(None, None, big, "q") == "ok"
        ev = json.load(open(log, encoding="utf-8"))
        assert len(ev) == 1 and ev[0]["image"] == "big.jpg" and ev[0]["new_size"][0] * ev[0]["new_size"][1] <= 1003520
        assert seen[-1][1] <= 1003520 and seen[0] == ("small.jpg", 640 * 480)

        # run the whole run() with a variant + fake model: meta records the variant, logs OOM; adapter + variant is blocked
        img = os.path.join(td, "img")
        os.makedirs(img)
        recs = []
        for i in range(4):
            Image.new("RGB", (4000, 3000) if i == 2 else (64, 48)).save(os.path.join(img, f"{i}.jpg"))
            recs.append({"question_id": f"t{i}", "question": f"câu {i}?", "answers": ["ok"],
                         "image": f"{i}.jpg", "question_type": "unknown"})
        data = os.path.join(td, "data.json")
        _write_json(data, recs)
        cfgp = os.path.join(td, "cfg.yaml")
        with open(cfgp, "w", encoding="utf-8") as fp:
            yaml.safe_dump({**base, "eval": {"primary_metrics": ["exact_match", "vqa_accuracy", "anls"],
                                             "secondary_metrics": ["token_f1"], "anls_threshold": 0.5}}, fp,
                           allow_unicode=True)
        common = dict(dataset="vitextvqa_official", run_name="r1", drive_root=td, data_file=data,
                      out_root=os.path.join(td, "exp"), config=cfgp, chunk=3, image_dir=img,
                      model="fake", processor="fake", generate_fn=fake_gen)
        r = run(**common, variant="qwen2vl7b_paper")
        assert r["meta"]["variant"] == "qwen2vl7b_paper" and r["meta"]["model_id"] == QWEN2VL7B
        assert r["meta"]["backbone"] == "qwen2_vl" and r["meta"]["quantization"]["4bit"] is None
        assert r["meta"]["oom_fallback_images"] == ["2.jpg"] and r["metrics"]["exact_match"] == 1.0
        try:
            run(**{**common, "run_name": "r1"})            # same folder, variant removed -> signature mismatch -> blocked
            raise AssertionError("mixed variants not blocked")
        except ValueError:
            pass
        try:
            run(**{**common, "run_name": "r1x"}, variant="qwen2vl7b_b1cfg", adapter="/x")
            raise AssertionError("adapter + variant not blocked")
        except ValueError:
            pass
    _log("oom fallback OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Batched, resumable inference/eval (ViVQA-VLM).")
    ap.add_argument("--dataset", choices=list(DATASETS))
    ap.add_argument("--run_name", help="Output folder name, e.g. W05_zeroshot_qwen25vl_vitextvqa_test2000_seed42")
    ap.add_argument("--drive_root", default=DEFAULT_DRIVE_ROOT)
    ap.add_argument("--data_file", default=None, help="Override the dataset's default data file")
    ap.add_argument("--out_root", default=None, help="Default <drive_root>/experiments")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/qwen_lora.yaml"))
    ap.add_argument("--mode", default=None, help="Override prompting.mode (zero_shot, ocr, ...)")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None, help="Take only the first N samples (quick test)")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter folder (e.g. <drive>/adapters/<run>/epoch_1) -> evaluate B2; empty = zero-shot")
    ap.add_argument("--variant", default=None, choices=list(MODEL_VARIANTS),
                    help="Alternative backbone for R1/ablation (e.g. qwen2vl7b_paper); empty = baseline Qwen2.5-VL-3B")
    ap.add_argument("--few_shot_k", type=int, default=None,
                    help="Few-shot control: number of (text-only) examples taken from train; empty = zero-shot")
    ap.add_argument("--few_shot_seed", type=int, default=42)
    ap.add_argument("--ocr_backend", default=None, help="Backend of the OCR cache (paddleocr | paddledet_vietocr); requires --mode ocr")
    ap.add_argument("--ocr_cache", default=None, help="Override the OCR cache path")
    ap.add_argument("--ocr_template", default=OCR_DEFAULTS["template"], help="OCR line template in the prompt (v1 | v2)")
    ap.add_argument("--ocr_max_chars", type=int, default=OCR_DEFAULTS["max_chars"], help="Truncate OCR text beyond N characters")
    ap.add_argument("--ocr_min_conf", type=float, default=OCR_DEFAULTS["min_conf"], help="Drop OCR lines with confidence < threshold")
    ap.add_argument("--image_dir", default=None,
                    help="Image folder used instead of the /content copy (W14: EXIF-rotated images). Not part of run_signature")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    if not a.dataset or not a.run_name:
        ap.error("--dataset and --run_name are required (unless --selftest)")
    run(a.dataset, a.run_name, drive_root=a.drive_root, data_file=a.data_file, out_root=a.out_root,
        config=a.config, mode=a.mode, chunk=a.chunk, limit=a.limit, adapter=a.adapter, variant=a.variant,
        few_shot_k=a.few_shot_k, few_shot_seed=a.few_shot_seed,
        ocr_backend=a.ocr_backend, ocr_cache=a.ocr_cache, ocr_template=a.ocr_template,
        ocr_max_chars=a.ocr_max_chars, ocr_min_conf=a.ocr_min_conf, image_dir=a.image_dir)


if __name__ == "__main__":
    main()
