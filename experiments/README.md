# experiments/

One folder per run: `Wxx_<name>/` (e.g. `W07_B1_zeroshot_qwen25vl_vivqa_test_bf16_L4_seed42/`).

Each run records: split, seed, hardware, hyper-parameters, EM, VQA-Acc, ANLS, training time, inference time (`metrics.json`, `predictions.json`, `run_signature.json`, `train_log.json`, summaries).

The contents of the run folders are kept **verbatim** as the original evidence record (some summaries and verdict labels are in Vietnamese); they are referenced by sha256 and compared against by the analysis scripts.
