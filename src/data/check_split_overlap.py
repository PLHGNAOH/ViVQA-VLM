"""
check_split_overlap.py — Checks for data leakage between train/dev and test.

Problem: B2 (QLoRA, 1 epoch) raises ViVQA EM from 0.22 to 0.74. Before trusting such a large gain we must rule out
that test data "leaked" into train. The script measures, it does NOT modify data:
    1. Images shared between splits (same image file name).
    2. Questions identical verbatim (after normalisation) between train and test, and identical (question, answer) pairs.
    3. Answer coverage: what % of test questions have a gold answer that appears in the set of training answers
       (measures how "closed-vocabulary" the dataset is — explains why learning the answer format helps so much).
    4. Top answers in train vs test.

Run (local machine or Colab):
    python -m src.data.check_split_overlap --data_dir "G:/My Drive/ViVQA-VLM/data/vivqa" \
        --splits train val test --out experiments/W07_data_checks/vivqa_split_overlap.json
    python -m src.data.check_split_overlap --data_dir "G:/My Drive/ViVQA-VLM/data/vitextvqa_official" \
        --splits train dev test --out experiments/W07_data_checks/vitextvqa_split_overlap.json
Test: python -m src.data.check_split_overlap --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from src.eval.metrics import normalize_vi  # noqa: E402


def _load(path: str) -> List[Dict[str, Any]]:
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw["data"] if isinstance(raw.get("data"), list) else list(raw.values())
    return raw


def _answers(r: Dict[str, Any]) -> List[str]:
    a = r.get("answers")
    if a is None:
        a = [r.get("answer", "")]
    return [str(x) for x in (a if isinstance(a, list) else [a]) if str(x).strip()]


def _qnorm(q: str) -> str:
    return " ".join(normalize_vi(q).split())


def analyze(splits: Dict[str, List[Dict[str, Any]]], test_name: str = "test") -> Dict[str, Any]:
    imgs = {k: {os.path.basename(str(r.get("image", ""))) for r in v} for k, v in splits.items()}
    test = splits[test_name]
    out: Dict[str, Any] = {"sizes": {k: len(v) for k, v in splits.items()},
                           "num_images": {k: len(v) for k, v in imgs.items()}}
    out["image_overlap_with_test"] = {k: len(imgs[k] & imgs[test_name]) for k in splits if k != test_name}
    test_q = Counter(_qnorm(r["question"]) for r in test)
    test_qa = Counter((_qnorm(r["question"]), normalize_vi(_answers(r)[0])) for r in test if _answers(r))
    test_img_q = {(os.path.basename(str(r.get("image", ""))), _qnorm(r["question"])) for r in test}
    out["question_overlap_with_test"] = {}
    for k, v in splits.items():
        if k == test_name:
            continue
        qs = {_qnorm(r["question"]) for r in v}
        qas = {(_qnorm(r["question"]), normalize_vi(_answers(r)[0])) for r in v if _answers(r)}
        img_q = {(os.path.basename(str(r.get("image", ""))), _qnorm(r["question"])) for r in v}
        out["question_overlap_with_test"][k] = {
            "test_questions_seen_verbatim": sum(c for q, c in test_q.items() if q in qs),
            "test_question_answer_pairs_seen": sum(c for qa, c in test_qa.items() if qa in qas),
            "same_image_and_question": len(img_q & test_img_q),
        }
    train_name = next(k for k in splits if k != test_name)
    train_ans = {normalize_vi(a) for r in splits[train_name] for a in _answers(r)}
    covered = sum(1 for r in test if _answers(r) and normalize_vi(_answers(r)[0]) in train_ans)
    out["test_answer_in_train_vocab"] = {"train_split": train_name, "covered": covered, "total": len(test),
                                         "pct": round(100 * covered / max(len(test), 1), 2),
                                         "train_unique_answers": len(train_ans)}
    for k in (train_name, test_name):
        c = Counter(normalize_vi(_answers(r)[0]) for r in splits[k] if _answers(r))
        out[f"top20_answers_{k}"] = c.most_common(20)
    return out


def _selftest() -> None:
    tr = [{"question": "màu của con mèo là gì", "answers": ["màu đen"], "image": "a.jpg"},
          {"question": "cái gì trên bàn", "answers": ["cái cốc"], "image": "b.jpg"}]
    te = [{"question": "Màu của con mèo là gì?", "answers": ["đen"], "image": "c.jpg"},
          {"question": "cái gì ở đâu", "answers": ["con chó"], "image": "b.jpg"}]
    r = analyze({"train": tr, "test": te})
    assert r["image_overlap_with_test"]["train"] == 1
    q = r["question_overlap_with_test"]["train"]
    assert q["test_questions_seen_verbatim"] == 1 and q["test_question_answer_pairs_seen"] == 1, q
    assert q["same_image_and_question"] == 0
    assert r["test_answer_in_train_vocab"]["covered"] == 1     # "đen" (after removing "màu ") appears in train
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Check train/dev -> test leakage (read-only).")
    ap.add_argument("--data_dir")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    help="Split file names (without .json); the LAST split is test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    splits = {s: _load(os.path.join(a.data_dir, f"{s}.json")) for s in a.splits}
    res = analyze(splits, test_name=a.splits[-1])
    res["data_dir"] = a.data_dir.replace("\\", "/")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("top20")}, ensure_ascii=False, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("Ghi ->", a.out)


if __name__ == "__main__":
    main()
