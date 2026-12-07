# src/adaptation — LoRA / QLoRA training

> **Hard constraint (PEFT-only):** only PEFT is allowed — LoRA or QLoRA (4-bit / 8-bit).
> **NO** full fine-tuning of the VLM. Every improvement is compared with the reproduced baseline on the **same dataset split, same seed, same hardware protocol**.
> Target runtime: Google Colab Pro/Premium or a university GPU server.

| File | Purpose |
|---|---|
| `train_qlora.py` | QLoRA (4-bit NF4) training of Qwen2.5-VL on ViVQA / ViTextVQA, with OCR-aware prompts (`--mode ocr`), mixed datasets (`--mix`, shared adapter SH), resumable checkpoints and a run signature |
| `lora_targets.py` | LoRA target-module presets (attention-only q/k/v/o, all-linear in the LLM) + a check that LoRA never leaks into the vision encoder |

Adapter weights → `adapters/` on Drive (large files are not committed). Config → `configs/qwen_lora.yaml`.
