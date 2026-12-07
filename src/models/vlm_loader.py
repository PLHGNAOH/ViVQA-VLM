"""
vlm_loader.py — Loads the baseline VLM and attaches PEFT (LoRA/QLoRA).

This module EMBODIES THE HARD CONSTRAINT of the project: "PEFT-only, no full fine-tuning".
All original VLM weights are FROZEN; only the LoRA adapter (~0.3–1% of parameters)
is trained. `load_vlm_for_training` prints the number of trainable parameters so it can be
PASTED DIRECTLY into the report as evidence of compliance.

Two main entry points:
    - load_vlm_for_inference(cfg): loads the base model (zero-shot / baseline eval).
    - load_vlm_for_training(cfg):  loads the model + attaches LoRA (adaptation stage).

Note on multiple backbones:
    The project brief (PDF) allows choosing 1 of BLIP-2 / Florence-2 / Qwen2.5-VL. This code defaults to
    Qwen2.5-VL (recommended: strong on Vietnamese scene text, has a light 3B variant). To switch
    backbone, just add a branch in `_load_base_model` and adjust `lora.target_modules`
    in the config to match the attention layer names of that architecture.
"""
from __future__ import annotations
from typing import Dict, Tuple, Any
import torch


# =============================================================================
# Utility: convert the dtype string in the config -> torch.dtype
# =============================================================================
def _resolve_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32}.get(name, torch.float16)


# =============================================================================
# 1) 4-bit quantisation configuration (QLoRA)
# =============================================================================
def _build_quant_config(cfg: Dict[str, Any]):
    """
    Build a BitsAndBytesConfig from the `quantization` section of the config.
    Returns None if quantisation is off (LoRA then runs in fp16 -> needs more VRAM).
    """
    q = cfg.get("quantization", {})
    if not q.get("enabled", False):
        return None

    from transformers import BitsAndBytesConfig  # lazy import so that a bitsandbytes error does not block the whole file
    return BitsAndBytesConfig(
        load_in_4bit=q.get("load_in_4bit", True),
        bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=_resolve_dtype(q.get("bnb_4bit_compute_dtype", "bfloat16")),
    )


# =============================================================================
# 2) Load the base model + processor for the backbone
# =============================================================================
def _load_base_model(cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    """
    Load the pretrained checkpoint + the matching processor.
    'processor' is the VLM's MULTIMODAL preprocessor (image + text) — it fully replaces
    the hand-built vocabulary + manual tokenisation of the old LSTM repo.
    """
    m = cfg["model"]
    backbone = m.get("backbone", "qwen2_5_vl")
    quant_config = _build_quant_config(cfg)
    dtype = _resolve_dtype(m.get("torch_dtype", "bfloat16"))

    if backbone == "qwen2_5_vl":
        # Requires transformers >= 4.49. On ImportError -> upgrade transformers.
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            m["model_id"],
            quantization_config=quant_config,   # None if not QLoRA
            torch_dtype=dtype,
            device_map="auto",                   # spread the model over the available GPU automatically
        )
        # min/max_pixels: limit image resolution -> control VRAM & speed
        processor = AutoProcessor.from_pretrained(
            m["model_id"],
            min_pixels=m.get("min_pixels"),
            max_pixels=m.get("max_pixels"),
        )
        return model, processor

    # ----- Extension point for other backbones (SV1 may add more) -----
    # if backbone == "blip2":
    #     from transformers import Blip2ForConditionalGeneration, Blip2Processor
    #     ... LoRA target_modules for BLIP-2 are usually ["q", "v"] of the attention layers ...
    # if backbone == "florence2":
    #     ... Florence-2 needs trust_remote_code=True ...
    raise NotImplementedError(
        f"Backbone '{backbone}' is not supported yet. Add a branch in _load_base_model()."
    )


# =============================================================================
# 3) Public API
# =============================================================================
def load_vlm_for_inference(cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    """
    Load the VLM in INFERENCE mode (no LoRA).
    Used for: reproducing the zero-shot baseline, and evaluating every prompting configuration.
    """
    model, processor = _load_base_model(cfg)
    model.eval()
    return model, processor


def load_vlm_for_training(cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    """
    Load the VLM + ATTACH a LoRA adapter for the adaptation stage (PEFT).

    Procedure:
        1. Load the base model (quantised to 4-bit if QLoRA is on).
        2. prepare_model_for_kbit_training: enable gradient checkpointing, keep
           layernorm in fp32... — a mandatory preparation step before putting LoRA on a 4-bit model.
        3. get_peft_model: insert LoRA into the specified attention layers.
        4. Print the number of trainable parameters (evidence of NO full fine-tuning).
    """
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model, processor = _load_base_model(cfg)

    if cfg.get("quantization", {}).get("enabled", False):
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg["training"].get("gradient_checkpointing", True),
        )

    lcfg = cfg["lora"]
    lora_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        bias=lcfg.get("bias", "none"),
        task_type="CAUSAL_LM",                          # VLM sinh text -> causal LM
        target_modules=lcfg["target_modules"],
    )
    model = get_peft_model(model, lora_config)

    # === KEY LINE for the report ===
    # Expected output: trainable params ~ a few million / total ~ a few billion  => <1%.
    model.print_trainable_parameters()

    return model, processor


# --- Check the configuration WITHOUT loading the model (saves network/VRAM) ---
if __name__ == "__main__":
    import yaml, sys
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/qwen_lora.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print("Backbone     :", cfg["model"]["backbone"])
    print("Model ID     :", cfg["model"]["model_id"])
    print("QLoRA 4-bit  :", cfg["quantization"]["enabled"])
    print("LoRA target  :", cfg["lora"]["target_modules"])
    print("=> Config is valid. Run load_vlm_for_training(cfg) on Colab to actually load it.")
