# ViVQA-VLM

**Efficient Vietnamese Visual Question Answering using Vision-Language Models** — Capstone project (FPT University, project code FA26AI29 / group GFA26AI35).

The system takes an **image** and a **Vietnamese question** and returns a **Vietnamese answer**. It adapts a reproduced vision-language model (**Qwen2.5-VL-3B-Instruct**) **with PEFT only (QLoRA, 4-bit NF4) — no full fine-tuning** — and adds an OCR-aware prompt (PaddleOCR text detection + VietOCR text recognition). Benchmarks: **ViVQA** (general questions) and **ViTextVQA** (scene-text questions). Primary metrics: **Exact Match (EM) · VQA Accuracy · ANLS**; token-F1 is a secondary metric. The study includes an **ablation study**, **error analysis** and a **hallucination analysis** (POPE-vi). Every run logs its data split, seed, hardware, hyper-parameters, library versions and train/inference time.

> **About this snapshot.** This folder is the source-code snapshot submitted to EduNext. It is an English-translated copy of repository commit `7c9d07a` (public repository `PLHGNAOH/ViVQA-VLM`). Only comments, docstrings, console/log messages, command-line help texts and documentation were translated; program logic, identifiers and data strings are unchanged (see *Language note* below).

## Final deliverables

1. **Demo code** — research prototype (Gradio web UI): upload an image, ask in Vietnamese, see the answer with a confidence level and OCR evidence (`src/prototype/`).
2. **Slides** — final defense deck (submitted separately).
3. **Thesis** — LaTeX thesis written on Overleaf (submitted separately as PDF).

## Folder structure (this snapshot)

```text
ViVQA-VLM/
├── README.md                 # this file
├── requirements.txt          # basic libraries (local CPU use)
├── requirements-colab.txt    # PINNED libraries to reproduce on Colab L4 (W14)
├── demo.cmd                  # Windows launcher for the local demo
├── docs/
│   ├── REPRODUCE.md          # how to reproduce every official number + the prototype
│   ├── Glossary.md           # glossary of terms
│   └── W14/official_models.md  # table of official models (generated from configs/official_models.json)
├── configs/                  # qwen_lora.yaml, pope_vi_objects.json, official_models.json (record of official models)
├── src/
│   ├── data/                 # dataset preparation, OCR + cache (ocr.py), EXIF audit (exif_audit.py)
│   ├── models/               # VLM loader
│   ├── prompting/            # prompt builder
│   ├── adaptation/           # PEFT: train_qlora.py (QLoRA 4-bit), lora_targets.py
│   ├── eval/                 # run_baseline.py, metrics, paired tests, ablations, POPE-vi, error analysis, repro_manifest.py
│   └── prototype/            # app.py (Gradio), core.py, ocr_worker.py, infer.py (command line), demo_examples.py
├── notebooks/                # 00–29: one notebook = one experiment, "Run all" on Colab (see docs/REPRODUCE.md)
└── experiments/              # one folder per run (Wxx_<name>): metrics, predictions, signatures, logs
```

Not included in this snapshot (kept on Google Drive or in the GitHub history): datasets and images (`data/`), LoRA adapters (`adapters/`, ~30 MB each; the prototype adapter SH is submitted separately as `Adapter_SH.zip`), and the weekly design records `docs/Wxx/` (pre-registered rules and weekly reports).

## Setup

```bash
# Python 3.10+ (a dedicated virtual environment is recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Stack: Python · PyTorch · Hugging Face `transformers` / `peft` / `bitsandbytes` · PaddleOCR / VietOCR · Gradio.
Actual compute: **Google Colab Pro** (L4 for training / evaluation / prototype, T4 for building the OCR cache); no university GPU server was available (W06).

**Reproducing the results:** [`docs/REPRODUCE.md`](docs/REPRODUCE.md) · pinned libraries: [`requirements-colab.txt`](requirements-colab.txt) · official models + adapter sha256: [`docs/W14/official_models.md`](docs/W14/official_models.md) · command-line inference: `python -m src.prototype.infer --official sh --image … --question …`

## Team roles (4 students)

| Student | Area | Main responsibilities |
|---|---|---|
| SV1 | VLM / Baseline | Reproduce the baseline (Qwen2.5-VL-3B; BLIP-2 and Florence-2 were surveyed) |
| SV2 | Dataset / OCR | ViVQA, ViTextVQA, PaddleOCR / VietOCR, splits + seeds |
| SV3 | PEFT / Training | LoRA / QLoRA, OCR-aware prompting |
| SV4 | Evaluation / Deployment | EM / VQA-Acc / ANLS, ablations, hallucination, prototype |

## Hard constraints (PEFT-only)

- Fine-tuning uses **only** LoRA / QLoRA (4-bit or 8-bit). **No** full fine-tuning.
- Every improvement is compared with the reproduced baseline under the **same split · same seed · same hardware protocol**.
- Everything runs on Colab Pro/Premium (or a university GPU).

## Where to start

1. Read [`docs/REPRODUCE.md`](docs/REPRODUCE.md) (re-run every official number and the prototype).
2. Offline checks without a GPU: `python -m src.eval.metrics`, `python -m src.prompting.builder`, and the `--selftest` loop in `docs/REPRODUCE.md` §7.
3. Local Windows demo: see `src/prototype/README.md` (`demo.cmd`).

## Language note

The research targets **Vietnamese** VQA, so some strings are Vietnamese **by design** and were intentionally left untranslated:
model prompts and answer-format instructions, yes/no tokens (`có` / `không`), dataset questions/answers and test fixtures, Vietnamese keyword lists used by the question-type classifier and the metrics, the Vietnamese demo UI labels, and the verdict/report labels that are stored in (and compared against) the experiment logs under `experiments/`. The experiment logs themselves (`experiments/`) and notebook cell outputs are kept verbatim as the original evidence record.
