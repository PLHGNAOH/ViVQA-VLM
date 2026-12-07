# ViVQA-VLM reproduction guide (reproducibility package — master §10)

> Goal: a person **outside the team** can rebuild every official number of the thesis and run the prototype using only this repository + the Drive folder `ViVQA-VLM/` (adapters, images, OCR caches).
> Official results table: [`docs/W14/official_models.md`](W14/official_models.md), generated automatically from [`configs/official_models.json`](../configs/official_models.json) by `python -m src.eval.repro_manifest --build` (never typed by hand).
> Every decision rule (thresholds, statistical tests) was **pre-registered** in `docs/Wxx/README.md` of the corresponding week and committed before the run.

## 0. Contents of the package

| Component (master §10) | Location |
|---|---|
| Source code | `src/` (data · adaptation · eval · prompting · prototype) |
| LoRA / QLoRA adapters | Drive `ViVQA-VLM/adapters/<run>/epoch_N/` (`adapter_model.safetensors` + `adapter_config.json`, ~30 MB per adapter). **Not** in git. sha256 recorded in `configs/official_models.json` |
| Configuration files | `configs/qwen_lora.yaml` (model, quantisation, LoRA, training, eval), `configs/pope_vi_objects.json`, `experiments/W08_ocr_select_dev300_L4_seed42/ocr_selection.json` (frozen OCR configuration) |
| Inference scripts | `python -m src.prototype.infer` (command line) · `python -m src.prototype.app` (Gradio interface) |
| Re-run README | this file |
| Experiment logs | `experiments/<run>/` — `metrics.json`, `predictions.json`, `run_signature.json`, `train_log.json` (split, seed, hardware, hyper-parameters, time, library versions, git commit) |

## 1. Environment

- **Machine:** Google Colab Pro. **L4** (24 GB) for training / evaluation / prototype; **T4** for building the OCR caches. No full fine-tuning (QLoRA 4-bit NF4 only).
- **Libraries:** pinned in [`requirements-colab.txt`](../requirements-colab.txt).
  - `torch` is the version pre-installed on Colab: 2.11.0 + CUDA 13.0, recorded in every `train_log.json` / `metrics.json`.
  - `transformers==5.17.0` is pinned; every main run used this version.
- **PaddleOCR GPU installed alongside torch** must follow exactly the procedure in notebooks 19 / 24 / 28, section 2. Reason: `paddlepaddle-gpu` (CUDA 12.6) overwrites torch's NCCL and breaks `import torch`. The procedure has 4 steps:
  1. snapshot torch's list of `nvidia-*` packages;
  2. install Paddle;
  3. reinstall torch's NCCL;
  4. check both in separate processes.
- **VietOCR:** `pip install --no-deps vietocr==0.3.13`, then `pip install gdown einops`. The PyPI release pins `pillow==10.2.0` and would downgrade Colab's Pillow.
- **Drive:** mounted at `/content/drive/MyDrive/ViVQA-VLM`. Every notebook sets `DRIVE_ROOT` to this path.
- **Each notebook:** open it from GitHub (File → Open notebook → GitHub → `PLHGNAOH/ViVQA-VLM`) → choose the GPU stated at the top of the notebook → **Run all**. The notebook checks the sha256 of data / cache / adapter before spending GPU time and releases the runtime when it finishes.

## 2. Data

| Step | Command / notebook | Check |
|---|---|---|
| ViVQA | `python -m src.data.prepare_vivqa` → `data/vivqa/{train,test}.json` + COCO images | train 10,799 questions · test 3,001 questions |
| ViTextVQA (official release, HF gated `minhquan6203/ViTextVQA`, needs `HF_TOKEN`) | notebook `00_data_vitextvqa_official.ipynb` (`src/data/prepare_vitextvqa.py`) | train 35,159 · dev 5,155 · test 10,028 questions (answers from `ViTextVQA_test_gt.json`); subsets `test_subset2000_seed42.json`, `train_subset8000_byimage_seed42.json` (`src/data/make_train_subset.py`) |
| Split-leakage check | `python -m src.data.check_split_overlap` | ViTextVQA: 0 shared images; ViVQA: images shared between train and test → stratified report (W07, W09) |

The `data_file_sha256` of each run is stored in `configs/official_models.json`. Re-created data files must match this sha256.

## 3. OCR cache (PaddleOCR detection + VietOCR recognition, frozen in W08)

| Cache | Notebook (T4) | Record (sha256) |
|---|---|---|
| ViTextVQA (W08–W10, used by every official run) | `10_ocr_cache_vitextvqa.ipynb` (Parts A–D) | `experiments/W10_ocr_cache_fulltrain/ocr_cache_manifest.json` (`e7ce4f76d98c…`) |
| ViVQA (W11, for SH) | `19_ocr_cache_vivqa.ipynb` | `experiments/W11_ocr_cache_vivqa/ocr_cache_manifest.json` |
| ViTextVQA with the EXIF fix (W14, sensitivity row only) | `25_exif_ocr_audit_vitextvqa.ipynb` → `26_ocr_cache_exiffix_vitextvqa.ipynb` | `experiments/W14_exif_fix/ocr_cache_exiffix_manifest.json` (`41abe2ad85c5…`) |

**EXIF note (W14).** Before W14, the code detected text and cropped text lines on two differently oriented copies of the 184 ViTextVQA images that carry a rotation flag. The current `src/data/ocr.py` fixes this bug.
- To reproduce **exactly the W10 cache**: check out a commit from before W14 (e.g. `b9f7fd4`) when building the cache, and compare against the sha256 record above.
- A cache built with the current code matches the **fixed** cache (`_exiffix`).

Details and rules: `docs/W14/README.md` (GitHub repository).

## 4. Training + evaluation: official number ↔ notebook ↔ run

Full list (EM / ANLS / F1, adapter, sha256): [`docs/W14/official_models.md`](W14/official_models.md).

| Number in the thesis | Notebook (L4) | Train run → eval run |
|---|---|---|
| R0 — reproduction of Qwen2.5-VL-3B on TextVQA val (79.60 vs 79.3 published) | `06_r0_textvqa_repro_qwen25vl.ipynb` | — → `W07_R0_textvqa_val_qwen25vl3b_paper_bf16_L4` |
| B1 zero-shot (ViVQA 22.09 · ViTextVQA full test 29.12 EM) | `02_run_baseline_qwen25vl.ipynb`, `08_fulltest_vitextvqa_b1_b2.ipynb` | — → `W07_B1_zeroshot_…` |
| B2 QLoRA ViTextVQA (50.26 EM) | `04_qlora_qwen25vl.ipynb`, `08_…` | `W07_B2_qlora_r16_…_vitextvqa_ep1…` → `W07_B2_eval_…_testfull…` |
| **C3** QLoRA ViVQA, official (76.64 EM) | `16_qlora_vivqa_2epoch_select_qwen25vl.ipynb` | `W09_B2_qlora_r16_…_vivqa_ep2…` (epoch 2) → `W09_C3_eval_…_vivqa_test…` |
| **B3-full** OCR-aware QLoRA, official, main contribution (53.35 EM; +3.09 over B2) | `18_qlora_ocr_b3full_vs_b2_qwen25vl.ipynb` | `W10_B3full_qlora_…` → `W10_B3full_eval_…_testfull…` |
| B3-full sensitivity with EXIF-fixed OCR (53.63 EM) | `27_b3full_exiffix_testfull_qwen25vl.ipynb` | (W10 adapter) → `W14_B3full_eval_exiffix_…` |
| SH — shared adapter, used by the prototype (ViVQA 73.51 · ViTextVQA test2000 49.50) | `20_qlora_shared_adapter_qwen25vl.ipynb` | `W11_SH_qlora_…` → `W11_SH_eval_…` |

**Core commands** (every notebook calls these two commands with preset arguments):
```bash
python -m src.adaptation.train_qlora --dataset vitextvqa_official --run_name <run> --epochs 1 --save_steps 100 \
    --mode ocr --ocr_backend paddledet_vietocr --ocr_template v1 --ocr_max_chars 600 --ocr_min_conf 0.0
python -m src.eval.run_baseline --dataset vitextvqa_official --data_file <…/test.json> --run_name <run_eval> \
    --chunk 500 --adapter <Drive>/adapters/<run>/epoch_1 --mode ocr --ocr_backend paddledet_vietocr \
    --ocr_template v1 --ocr_max_chars 600 --ocr_min_conf 0.0
```
- Dropping the `--mode ocr …` arguments gives B2 / C3.
- Dropping `--adapter` gives B1.
- The shared configuration (Qwen2.5-VL-3B-Instruct, bf16, 4-bit NF4 + double quantisation, `max_pixels` 401,408, greedy decoding, `max_new_tokens` 32, seed 42, LoRA r16 / α32 on the LLM's q/k/v/o, lr 2e-4, effective batch 16, warmup 3%) lives in `configs/qwen_lora.yaml`.
- `run_signature.json` prevents a run from being continued with a different configuration.

**Determinism:** evaluation is greedy and processes one question at a time.
- Re-running on the same GPU type (L4) gives **100% identical** predictions: W13 R-PAR; W14 V5 with 9,902 / 9,902 questions.
- On a different GPU (T4 ↔ L4) the OCR may differ slightly on a few images (W13 / W14), so use exactly the GPU type stated in the notebook.

## 5. Analyses (CPU only, read `experiments/`)

| Analysis | Command / notebook | Output |
|---|---|---|
| Full evaluation table (metrics recomputed from `predictions.json`) | `python -m src.eval.full_eval_table` | `experiments/W11_full_eval_table/` |
| Paired comparison (McNemar, bootstrap) | `python -m src.eval.compare_runs --run_a … --run_b … --out …` | `paired_*.json` files |
| Stability over 3 seeds (42 / 43 / 44) | notebook `14_b3_seed_stability_qwen25vl.ipynb`, `src/eval/seed_stability.py` | `experiments/W09_B3_seed_stability_test2000_L4/` |
| 2×2 table: OCR at training × OCR at test | notebook `15_ocr_factorial_fulltest_qwen25vl.ipynb`, `src/eval/factorial_2x2.py` | `experiments/W09_ocr_factorial_2x2_test2000_L4_seed42/` |
| LoRA rank / module ablation | notebook `17_lora_ablation_rank_modules_qwen25vl.ipynb`, `src/eval/lora_ablation.py` | `experiments/W10_lora_ablation_test2000_L4_seed42/` |
| POPE-vi hallucination | notebook `21_pope_vi_hallucination_qwen25vl.ipynb`, `src/eval/pope_vi.py` | `experiments/W12_pope_vi_L4_seed42/` |
| Automatic error analysis + manual labelling | `src/eval/error_analysis.py`, `src/eval/audit_w12.py` | `experiments/W12_error_analysis/`, `W12_error_audit/` |
| EXIF bug in the OCR cache | notebooks 25 → 26 → 27, `src/data/exif_audit.py` | `experiments/W14_exif_audit_vitextvqa/`, `W14_exif_fix/` |

## 6. Prototype

- **Interface:** notebook `28_prototype_v2_live_demo_sh_qwen25vl.ipynb` (L4). The notebook checks R-OCR v2 / R-LIVE v2 and then opens the Gradio link. Guides: `docs/W13/Prototype_Guide.md`, demo-video script: `docs/W14/Demo_Script.md` (GitHub repository).
- **Command line** (after installing the libraries as in notebook 28, section 2):
  ```bash
  python -m src.prototype.infer --official sh --drive_root /content/drive/MyDrive/ViVQA-VLM \
      --image photo.jpg --question "cửa hàng này tên là gì?" --question "trong ảnh có xe máy không?" --out results.jsonl
  ```
  (The two example questions are Vietnamese test inputs: "What is the name of this shop?" and "Is there a motorbike in the image?")
  `--official sh` loads the SH adapter and checks its sha256 against `configs/official_models.json`. To try it without a GPU, add `--mock`.
- **The prototype is exactly the evaluated system:** W13 R-PAR 100%; W14 R-OCR v2 / R-LIVE v2 100% / 100% (`docs/W14/README.md`).

## 7. Quick checks before submission

```bash
python -m src.eval.repro_manifest --build                                   # rebuild the record from experiments/
python -m src.eval.repro_manifest --check_adapters "G:\My Drive\ViVQA-VLM"   # adapters on Drive match their sha256
for m in src.data.ocr src.data.exif_audit src.eval.run_baseline src.adaptation.train_qlora src.eval.full_eval_table \
         src.eval.prototype_live src.eval.prototype_check src.prototype.app src.prototype.infer src.prototype.demo_examples \
         src.prototype.ocr_worker src.eval.repro_manifest; do python -m $m --selftest; done
```

## 8. Known limitations (reported in the thesis)

1. Library versions: `torch`, `transformers`, `peft`, `paddleocr`, `paddlepaddle` are recorded in every run log. `bitsandbytes`, `accelerate`, `qwen-vl-utils` are not logged per run: they appear only in W04 (`experiments/W04_zeroshot_qwen25vl_seed42/env.json`) and in the W14 environment snapshot (`experiments/W14_env_freeze_L4.txt`). Both records show the same `bitsandbytes` 0.50.2 and `accelerate` 1.15.0.
2. Torch is the version pre-installed on Colab. If Colab changes its default, install exactly `torch==2.11.0` (CUDA 13.0) as recorded in the logs.
3. The W10 OCR cache has the EXIF bug on 1.256% of ViTextVQA test questions / 1.28% of train questions. The official numbers are kept under rule L3; the sensitivity row is in section 4.
4. ViTextVQA is a gated dataset: whoever reproduces the results must request access on Hugging Face.
