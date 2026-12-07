# src/prototype — web app

Upload a photo · ask a Vietnamese question · get the answer · confidence level · OCR text shown as evidence.

Runtime: Colab Pro/Premium (L4) or a university GPU server. The interface also runs on a CPU with a fake backend.

| File | Content |
|---|---|
| `core.py` (W13) | Core shared by the demo and the verification: generates the answer **exactly as in eval** (`build_inputs` + `generate_from_inputs`, plus log-probs), `yesno-detector-v1` + `normalize_yes_no` + the yes/no decision by the first-token margin compared with τ* = 4.85 (R-YB v3), confidence (`open_confidence`, `yes_no_confidence`, `conf_level`), and the `Backend` class used by the interface |
| `ocr_worker.py` (W13 step 7) | OCR running in a **separate process** (avoids the Paddle GPU ↔ torch conflict), with the same engine that built the cache; checks that the engine matches the cache |
| `app.py` (W13 step 7) | Gradio interface: confidence level High / Medium / Low (thresholds read from `experiments/W13_prototype_check_L4_seed42/prototype_check_summary.json`, no number displayed), OCR text + boxes + evidence, warnings, disclaimer; no images / questions are stored. The UI text is in Vietnamese by design (target users are Vietnamese speakers) |
| `infer.py` (W14 step 5) | Command-line inference for the evaluated system (`--official sh` checks the adapter sha256) |
| `demo_examples.py` (W14 step 4) | Selects interface / demo-video examples with a fixed rule (no hand-picking) |
| `bench_latency.py`, `diagnose_pipeline.py` | End-to-end latency benchmark and single-example diagnosis for the local Windows demo |
| `run_local_windows.ps1` | Launcher for the local Windows demo (called by `demo.cmd` at the repository root) |

Run:
```bash
python -m src.prototype.app --mock                     # fake backend, CPU: review the interface
python -m src.prototype.app --adapter <…/W11_SH_…/epoch_1> --share     # real model (L4, notebook 24)
```

Verification:
- Offline: `python -m src.prototype.app --selftest` · `python -m src.prototype.ocr_worker --selftest` · `python -m src.eval.prototype_check --selftest`
- GPU: notebook 23 (L4: parity with the W11 eval, confidence, detector).

Full run guide (Colab L4, fake backend, limitations, common issues): `docs/W13/Prototype_Guide.md` (GitHub repository) · notebook `notebooks/24_prototype_live_ocr_latency_sh_qwen25vl.ipynb` (set `UI_MINUTES = 20` to open the interface).

Rules and decisions: `docs/W13/README.md` (GitHub repository).

## Running on a Windows laptop (RTX 4 GB)

Environment measured on 2026-11-13: RTX 3050 Ti Laptop 4 GB · CPU i5-12500H · venv `D:\envs\vivqa-demo` · `HF_HOME=D:\hf_cache` · adapter `D:\vivqa_models\SH\epoch_1`.

### One-time installation (summary)

1. Python 3.11 + a venv outside the repository: `py -3.11 -m venv D:\envs\vivqa-demo`
2. `setx HF_HOME D:\hf_cache` (and set it in the current session). Keep the Hugging Face / pip caches on drive D:.
3. Install `torch==2.11.0` from `https://download.pytorch.org/whl/cu130`, then exactly the pins of `requirements-colab.txt` (`transformers==5.17.0`, `peft==0.21.2`, `accelerate==1.15.0`, `bitsandbytes==0.50.2`, `gradio==6.31.0`, `qwen-vl-utils==0.0.14`, `Pillow==11.3.0`) + a `torchvision` matching cu130; CPU OCR: `paddlepaddle==3.3.1` (not -gpu), `paddleocr==3.7.0`, `pip install --no-deps vietocr==0.3.13` + `gdown einops`.
4. Copy the SH adapter from Drive (`adapters/W11_SH_…/epoch_1`) → `D:\vivqa_models\SH\epoch_1`; the sha256 of `adapter_model.safetensors` must be `c9791e961aaa58fdcd7d9baafede3bd7bd8c902acc9cc43917306f1e0fecc354`.
5. Self-tests: `python -m src.prototype.app --selftest` · `python -m src.prototype.ocr_worker --selftest`.

### Commands

Quick way: `.\demo` (offline, parallel startup, opens the browser automatically in the **light theme** `http://127.0.0.1:7860/?__theme=light`, with the Zero-shot / Final Model selector) · `.\demo safe` (sequential startup, less RAM contention) · `.\demo share` (gradio.live link) · `.\demo nhom` (Final Model only, no selector) · or VS Code **Tasks** → `ViVQA demo (offline)` / `(safe)` / `(share)`.

## Model selector (v2.5)

Right below the question box there are exactly two options: **Zero-shot** (the base model, not improved) and **Final Model** (the team's final model). Presentation flow: upload an image, type a question, choose Zero-shot, press Trả lời and read the answer; then switch to Final Model and press Trả lời again on the same image and question. Only the answer of the selected model is shown each time. Changing the option does not re-run the model and does not clear the answer on screen.

Zero-shot uses the same weights with the adapter switched off (`disable_adapter`); it runs no OCR and does not take the yes/no τ path. Final Model follows the SH path exactly (OCR, τ, confidence level). `.\demo nhom` (flag `--no_model_selector`) runs only the Final Model, without the selector.

Roll back the code: `git checkout demo-pre-compare-20261128 -- src/prototype`.

When presenting on a projector: go fullscreen with **F11** and zoom the page with **Ctrl + '+'** (Ctrl + '-' to zoom out). For the dark theme run the PS1 with `-Dark` (no `?__theme=light`).

```powershell
# From the repository root (recommended):
.\demo
.\demo safe
.\demo share

# Full equivalents:
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Share
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline
# (optional) number of CPU OCR threads — default 12; the OCR strings are identical to 1 thread:
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -OcrThreads 12
# do not open the browser automatically:
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -NoBrowser
# dark theme (no ?__theme=light):
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -Dark
# sequential startup (= .\demo safe):
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -SequentialStart
# the Examples table is off by default; turn it back on:
powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -Examples
```

The **Examples** table is off by default (`.\demo` does not pass `--examples_json`); turn it on with `run_local_windows.ps1 -Offline -Examples`. The defense demo photos live in `demo_images/` in the local repository (git-ignored — never pushed).

**Startup (2026-11-16, RTX 3050 Ti 4 GB / 16 GB RAM, `OMP_NUM_THREADS=12`):** by default the **OCR worker starts in parallel with loading Qwen** — HTTP 200 after ≈ **27 s**; `.\demo safe` (sequential) ≈ **47 s**, about 20 s slower but with less RAM contention when VS Code + a browser are already open. Use **safe** if Task Manager shows RAM nearly full / a 16 GB machine swaps during startup. Logged: `sec_start_ocr_ready`, `sec_model_load`, `proc_rss_peak_gb` (RSS of the process + OCR, excluding shared/GPU memory), `sys_ram_used_peak_gb` / `sys_ram_total_gb` (psutil `virtual_memory`, sampled every 0.5 s until the server is ready). The machine must stay on during the demo. The prompt / generation parameters / min-max pixels / OCR model are unchanged.

### Latency (2026-11-15 **v2**, RTX 3050 Ti 4 GB, CPU OCR T\*=12)

Measured with `python -m src.prototype.bench_latency` (setting `OMP_NUM_THREADS=MKL_NUM_THREADS=12` **before** importing Paddle, as `run_local_windows.ps1` does) on `examples_local.json` (5 questions × 3 runs, median). Files: `docs/04_eval/latency/latency_*_2026-11-15_v2.csv` (the old v1 files are kept for comparison).

Version v1 (`t_ocr_det` median 13.8 s) was measured when Paddle may have been imported with 1 thread / cold — **not** representative of the demo. v2 matches B5 T\*=12 (~4–8 s end-to-end when OCR runs on every question).

| Stage (median of medians, s) | Baseline v2 (OCR every time) | (a) First question, asked immediately | (b) Background OCR already done | (c) Second question on the same image |
|---|---:|---:|---:|---:|
| OCR det | 4.86 | 4.89 | 0 | 0 |
| OCR rec | 0.06 | 0.06 | 0 | 0 |
| OCR total | 5.28 | 5.32 | 0 | 0 |
| Model | 1.15 | 1.18 | 0.91 | 0.94 |
| **End-to-end total** | **7.38** | **7.39** | **0.93** | **0.95** |

`t_ocr_det` by image size (baseline v2): 640×426 → 2.8 s · 800×600 → 4.9 s · 1536×2048 → 6.5–7.0 s. Larger images → slower detection (`limit_side_len` unchanged).

**A1 — OCR prefetch when an image is uploaded** · **A2 — sha1 cache (≤32 images)** · **A3 — timings in the Technical details panel.**

Parity vs the code before `bbe51d9` (7879d73): **5/5** on `examples_local.json`. vs `reference_outputs.json`: **5/5**.

**B1 / B2:** unchanged (B2 already uses `predict_batch`; B1 is not enabled on 4 GB).

### Why OCR runs on the CPU

4 GB of VRAM is only enough for Qwen2.5-VL-3B 4-bit + the adapter (~2.3–2.4 GB peak). OCR (PaddleOCR + VietOCR) runs in a separate process on the CPU (`--ocr_device cpu`) to avoid OOM and the Paddle GPU ↔ torch conflict (the same reason `ocr_worker` is used on Colab).

Paddle **sets `OMP_NUM_THREADS=1` on import** if the variable is unset → slow OCR. `run_local_windows.ps1` sets `OMP_NUM_THREADS` / `MKL_NUM_THREADS` before launching (default **12**). mkldnn stays off (`enable_mkldnn=False`, as in the CPU eval).

### CPU OCR thread sweep (30 B5b images, identical to T=1)

| T (OMP/MKL) | p50 (s/image) | p95 (s/image) | Matches cache | Identical to T=1 |
|---|---|---|---|---|
| 1 | 21.7 | 38.3 | 29/30 | 30/30 |
| 4 | 18.3 | 27.7 | 29/30 | 30/30 |
| 8 | 7.4 | 21.5 | 29/30 | 30/30 |
| **12 (T\*)** | **7.3** | **10.5** | 29/30 | **30/30** |

### B5 measurements with T\*=12 (3 demo questions, 2026-11-13)

First Qwen download: **1346.6 s** (one-off, at installation). Sequential startup (OCR + model + adapter, before parallel startup): **47.9 s** until the UI is ready; with parallel startup: median `sec_start_total` ≈ **20 s**. Peak VRAM ~**2.40 GB**; RAM ~11–12 GB (Task Manager). The answers are **identical** to the single-thread measurement.

| Question (slot) | Run 1 total / OCR / Qwen (s) | Run 2 (warm) | OCR share (run 1) | Answer (Vietnamese model output) | Level |
|---|---|---|---|---|---|
| ViTextVQA text (198.jpg) | 9.2 / 5.5 / 3.6 | 7.5 / 5.4 / 2.1 | ~60% | trẻ em phải đội mũ bảo hiểm khi đi xe máy ("children must wear a helmet on a motorbike") | High (Cao) |
| ViVQA counting | 3.9 / 2.9 / 1.0 | 4.0 / 3.0 / 1.0 | ~75% | hai ("two") | High (Cao) |
| Yes/no (real photo) | 8.3 / 7.1 / 1.2 | 8.1 / 7.1 / 1.1 | ~86% | không ("no") | Medium (Trung bình) |

Before (OMP=1): ~9–25 s per question in total; OCR took ~80–94% of each question's time. After (T\*=12): ~4–9 s per question; OCR still dominates but its absolute time dropped ~3×.

### CPU OCR vs the cache (B5b)

First 30 ViTextVQA images present in `paddledet_vietocr.json` (eval): **29/30** match the prompt string exactly (`" | "`, cut at 600 characters). With T=1: p50 **21.7 s**/image. One image differs (`11081.jpg`) — different hardware from the T4/L4 cache, the same phenomenon recorded in W14 R-OCR. T\*=12 keeps 29/30 cache matches and 30/30 identical strings vs T=1.

### Sharing

- `-Share` → public `*.gradio.live` link (Gradio).
- Same Wi-Fi: `http://<LAN-IP>:7860` (the script binds `0.0.0.0`).
- Defense: `-Offline` + `http://127.0.0.1:7860`.
