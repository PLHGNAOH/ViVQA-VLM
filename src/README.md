# `src/` — ViVQA-VLM code architecture

> This document explains *why* the code is organised this way and which requirement of the capstone brief each module satisfies.

## Core design principle

**Three independent axes, so that ablations run "under identical conditions" as the brief requires:**

1. **Model** (`models/vlm_loader.py`, `adaptation/train_qlora.py`) — loads the VLM + attaches LoRA. *Fixed* across ablations.
2. **Input/Prompt** (`prompting/builder.py`) — every prompt / OCR variant lives here.
3. **Measurement** (`eval/metrics.py`) — EM / VQA-Acc / ANLS, independent of the model.

Thanks to this separation, one row of an ablation table = changing `mode` (or one command-line flag), **without editing model code**.

## Module → brief requirement map

| File | Role | Brief requirement satisfied |
|------|------|------------------|
| `models/vlm_loader.py`, `adaptation/train_qlora.py` | Loads Qwen2.5-VL in 4-bit + LoRA; prints the % of trainable parameters | Baseline requirement + **training constraint (PEFT-only)** |
| `eval/metrics.py` | EM, VQA Accuracy, ANLS (+ breakdown by question type) | **Primary metrics** + error analysis |
| `prompting/builder.py` | Zero-shot / optimised / OCR-aware / few-shot prompts | **Ablation study** (OCR) |
| `configs/qwen_lora.yaml` | Every hyper-parameter of a run | **Reproducibility package** (config + seed + log) |
| `data/` | Dataset preparation, OCR cache, EXIF audit, split-leakage check | Data protocol + OCR |
| `eval/` | Evaluation runner, paired tests, ablations, POPE-vi, error analysis | Ablation + error + hallucination analysis |
| `prototype/` | Gradio demo + command-line inference | Final deliverable (demo) |

## Status (final)

All modules are complete; see `docs/REPRODUCE.md` for the commands and notebooks that produced every official number. The early scaffold plans (`train/train_lora.py`, `app/gradio_app.py`) were implemented as `adaptation/train_qlora.py` and `prototype/app.py`. Retrieval-augmented generation (RAG) was listed as optional in the brief and was **not** used in the final system.

## Running the OCR ablation (W08)

OCR runs in a **separate Colab session**, once, producing the cache `<drive>/data/<dataset>/ocr/<backend>.json`.
Every run (eval and train) only looks up the cache -> the baseline and the improvement receive the same OCR input.

```bash
# 1) Separate OCR session: pip install paddlepaddle(-gpu) paddleocr   (PaddleOCR 3.x)
#    VietOCR (backend paddledet_vietocr): pip install --no-deps vietocr && pip install gdown einops
python -m src.data.ocr --dataset vitextvqa_official --backend paddleocr --device gpu \
    --files dev_subset300_seed42.json --limit_images 100     # measure the speed first, then drop --limit_images
# 2) Eval with OCR (normal VLM session, no OCR libraries needed):
python -m src.eval.run_baseline --dataset vitextvqa_official --run_name <run> --mode ocr --ocr_backend paddleocr
# 3) Training with OCR (B3):
python -m src.adaptation.train_qlora --dataset vitextvqa_official --data_file <subset> --run_name <run> \
    --epochs 1 --mode ocr --ocr_backend paddleocr
```

The `ocr` prompt = the zero-shot prompt + exactly **one** OCR line placed before the question (an image without text -> identical
to zero-shot). Training and evaluation build the prompt with the same function `src.prompting.builder.prompt_for_sample`.
The OCR settings (backend, OCR model, template, `max_chars`, `min_conf`, sha256 of the cache part used) are stored in
`run_signature.json` -> changing any of them makes a new run. The final frozen configuration is PaddleOCR detection + VietOCR recognition (`paddledet_vietocr`, template v1, 600 characters).

## Offline smoke tests (no GPU needed)

```bash
# Check the metric logic (EM/VQA-Acc/ANLS)
python -m src.eval.metrics

# Show the prompt generated in each ablation mode
python -m src.prompting.builder

# Check that the config is valid (does not download the model)
python -m src.models.vlm_loader configs/qwen_lora.yaml
```

## Dependencies (installed on Colab)

```
torch  transformers  peft  bitsandbytes  accelerate  pyyaml  qwen-vl-utils
```
> `bitsandbytes` (4-bit) needs an NVIDIA GPU (Colab, or the Windows laptop described in `prototype/README.md`). The three smoke-test commands above are designed to run **without** these heavy packages. Exact versions: `requirements-colab.txt`.
