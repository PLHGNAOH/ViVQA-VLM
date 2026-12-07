# src/baseline — reproduce exactly 1 VLM

Choose **one**: BLIP-2 **or** Florence-2 **or** Qwen2.5-VL. The project reproduced **Qwen2.5-VL-3B-Instruct** (R0: TextVQA val 79.60 vs 79.3 published).

Protocol: zero-shot / official checkpoint first; logged in W05–W07. No full fine-tuning. The baseline runner itself lives in `src/eval/run_baseline.py` and `src/eval/run_textvqa_r0.py`.
