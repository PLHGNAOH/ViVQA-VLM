# src/eval — EM, VQA Accuracy, ANLS, hallucination

Primary metrics: Exact Match, VQA Accuracy, ANLS. BLEU/CIDEr are secondary only.

Every number must be tied to a run log: split, seed, hardware, time.

## Scripts

| Script | Purpose | Self-test |
|---|---|---|
| `metrics.py` | EM, VQA Accuracy, ANLS (+ token-F1 as a secondary metric), Vietnamese-aware normalisation | `python -m src.eval.metrics` |
| `run_eval.py` | Evaluation loop shared by the baseline and every ablation | — |
| `run_baseline.py` | Batched, resumable inference with a run signature. `--adapter` (B2), `--variant qwen2vl7b_paper/qwen2vl7b_b1cfg` (R1/R1b, Qwen2-VL-7B), `--data_file` (e.g. full ViTextVQA test), `--few_shot_k 5` (few-shot control, text-only examples from train) | `--selftest` |
| `compare_runs.py` | Paired comparison of 2 runs: exact McNemar (EM) + bootstrap CI95 (ANLS) | — |
| `paper_consistency.py` | Compares with the published numbers of the ViTextVQA paper, accounting for sampling error: Table 7 (100 questions) and ViTextBLIP-2 (Table 6, full test) | `--selftest` |
| `answer_format.py` | Answer-format diagnosis: word count, % containing the gold answer, % containing gold but EM wrong (post hoc) | `--selftest` |
| `stratify_by_overlap.py` | Splits results by degree of overlap with train (leakage) | `--selftest` |
| `run_textvqa_r0.py` | R0: reproduces TextVQA val for Qwen2.5-VL-3B (pipeline validation) | `--selftest` |
| `select_ocr_config.py`, `ocr_coverage.py` (W08) | Pre-registered OCR configuration selection on dev300; OCR coverage without text labels | `--selftest` |
| `seed_stability.py` (W09) | Aggregates `paired_*.json` files over several training seeds: mean ± std (ddof 1) + the conclusion under the pre-registered rule in `docs/W09/README.md` | `--selftest` |
| `factorial_2x2.py` (W09) | 2×2 table OCR at training × OCR at test: 4 simple effects (McNemar + ΔANLS CI95) + per-question interaction (bootstrap CI95) + pre-registered rule | `--selftest` |
| `b3full.py`, `lora_ablation.py` (W10) | Decision rules for B3-full and the LoRA rank/module ablation (H3, H4) | `--selftest` |
| `full_eval_table.py`, `question_types.py`, `shared_adapter.py` (W11) | Full evaluation table recomputed from `predictions.json`; keyword-rule question types; shared-adapter (SH) rule | `--selftest` |
| `pope_vi.py`, `error_analysis.py`, `audit_w12.py` (W12) | POPE-vi hallucination; automatic error analysis; manual error audit | `--selftest` |
| `yesno_calib.py` (W13) | "Yes" bias of SH: first-token scores (max per side) + repetition penalty as in `generate()` (v3), AUC, calibration set disjoint from POPE-vi, inference-time threshold τ, R-YB verdict (`docs/W13/README.md`) | `--selftest` |
| `prototype_check.py` (W13) | Prototype backend on SH's test sets: parity with the W11 eval (R-PAR), level-based confidence + ECE (R-CONF), yes/no detector (R-YB-det), question template 3 (`docs/W13/README.md`) | `--selftest` |
| `prototype_live.py` (W13) | The prototype running for real (live OCR in a separate process + model, the exact interface path): live OCR = cache (R-OCR), answers = W11 eval (R-LIVE), latency p50/p95, VRAM, the team's real photos (`docs/W13/README.md`) | `--selftest` |
| `repro_manifest.py` (W14) | Record of the official models (`configs/official_models.json`, `docs/W14/official_models.md`) + adapter sha256 check | `--selftest` |
| `token_budget.py` (W15) | Token budget per question (image / question / OCR line / answer) along Qwen's exact processor path; compared with the context window + KV cache; also image tokens if uncapped / capped at 1,280. Verified on 150 questions per set with the full processor path (Review 2 feedback G1, notebook 29) | `--selftest` |
| `metric_tokenization.py` (W15) | Normalisation ladder S0→S6 (EM at each stage, % of gold answers changed) + syllable-level vs word-level token-F1 (pyvi word segmentation), ΔF1 CI95, run ranking (Review 2 feedback G2–G3). Runs from the `predictions.json` files in the repository, no GPU needed | `--selftest` |
| `realphotos_local.py`, `find_degraded.py`, `probe_breakdown.py` | Local real-photo check of the demo path; detection of degraded answers; fp16 vs fp32 probe breakdown | `--selftest` (realphotos_local only) |

Manual review (W07): `python -m src.data.make_audit_sheet` creates `audit/W07/W07_audit_400.xlsx` + images on Drive (data_audit: 200 train rows, error_audit: 200 questions B2 got wrong).
