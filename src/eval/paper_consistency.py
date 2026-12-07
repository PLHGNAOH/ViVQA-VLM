"""
paper_consistency.py — Places the team's results next to the PUBLISHED numbers of the ViTextVQA paper, taking sampling error into account.

Problem: comparing one of our numbers with one number in the paper by eye ("28.8 is close to 28.0 -> consistent") is not
enough: the paper's number is also an ESTIMATE with an error. Table 7 of the ViTextVQA paper scores only 100 randomly chosen
test questions, so the standard error of EM is about 4.5 points (a 95% confidence interval about ±9 points wide).
This script makes error-controlled comparisons, with rules FIXED BEFORE running:

  (1) consistency_vs_paper — R1 (Qwen2-VL-7B zero-shot) vs Table 7 (n=100):
      z = (ours - paper) / sqrt(s^2/100 + s^2/n_ours), s = per-question standard deviation of our run.
      |z| <= 1.96 -> "CONSISTENT with the paper" (cannot reject that they are the same level); otherwise -> "DIFFERENT".
      The "minimum detectable effect" (MDE) is reported too, so "consistent" is not read as "proven identical".
  (2) claim_vs_published — B1/B2 full test (10,028 questions) vs ViTextBLIP-2 (Table 6, full test):
      our bootstrap CI95 lies ENTIRELY above the published number -> "HIGHER"; entirely below -> "LOWER";
      otherwise -> "INDISTINGUISHABLE". The published number is treated as fixed (the paper reports no error).

Limitations (must be stated in the report): the paper does NOT publish its prompt, checkpoint or normalisation for EM/F1.
Our F1 is token-F1 on strings normalised with normalize_vi (NFC, lower case, punctuation removed, tone marks
kept). A different normalisation can shift results by a few points -> every conclusion here means "within sampling error,
assuming an equivalent scoring method".

Source: Nguyen Q.V. et al., "ViTextVQA: A Large-Scale Visual Question Answering Dataset for Evaluating
Vietnamese Text Comprehension in Images", Expert Systems with Applications (2025), arXiv:2404.10652v5 —
Table 6 (ViTextBLIP-2, full test) and Table 7 (100 random test questions, zero-shot).

Run:   python -m src.eval.paper_consistency --run experiments/<run> --mode table7
       python -m src.eval.paper_consistency --run experiments/<run> --mode vitextblip2
Test:  python -m src.eval.paper_consistency --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from src.eval.metrics import exact_match, token_f1  # noqa: E402

PAPER_SOURCE = ("Nguyen et al., ViTextVQA, Expert Systems with Applications 2025, arXiv:2404.10652v5")
TABLE7_QWENVL7B = {"what": "Table 7, dòng 'QwenVL-7b', zero-shot, 100 câu test ngẫu nhiên (prompt/checkpoint không công bố)",
                   "em": 28.00, "f1": 53.80, "n": 100}
TABLE6_VITEXTBLIP2 = {"what": "Table 6, ViTextBLIP-2 (SOTA của paper), full test",
                      "em": 25.48, "f1": 53.95,
                      "note": "Table 10/12 cùng paper ghi 24,83 EM / 52,51 F1 cho mô hình đầy đủ; paper không giải thích"}
Z95 = 1.959964


def per_sample_scores(records: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Per-question EM and token-F1 (0..1), using exactly the team pipeline's metric."""
    return {"em": [exact_match(r["prediction"], r["answers"]) for r in records],
            "f1": [token_f1(r["prediction"], r["answers"]) for r in records]}


def _mean_sd(xs: List[float]):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1) if n > 1 else 0.0
    return m, math.sqrt(var)


def consistency_vs_paper(scores: List[float], paper_pct: float, paper_n: int) -> Dict[str, Any]:
    """Rule (1). scores: per-question scores 0..1 of the group; paper_pct: published figure (%) over paper_n questions."""
    n = len(scores)
    m, s = _mean_sd(scores)
    se_diff = s * math.sqrt(1.0 / paper_n + 1.0 / n)
    diff = 100 * m - paper_pct
    z = diff / (100 * se_diff) if se_diff > 0 else (0.0 if diff == 0 else math.inf)
    half_paper = 100 * Z95 * s / math.sqrt(paper_n)
    return {"ours_pct": round(100 * m, 2), "paper_pct": paper_pct, "n_ours": n, "n_paper": paper_n,
            "diff_points": round(diff, 2), "z": round(z, 3),
            "paper_ci95_pct": [round(paper_pct - half_paper, 2), round(paper_pct + half_paper, 2)],
            "min_detectable_diff_points": round(100 * Z95 * se_diff, 2),
            "verdict": "NHẤT QUÁN với paper" if abs(z) <= Z95 else "LỆCH so với paper"}


def bootstrap_ci(scores: List[float], n_boot: int = 10_000, seed: int = 42) -> List[float]:
    """Percentile CI95 of the mean (0..1). Uses numpy (available on Colab)."""
    import numpy as np
    a = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(0, n_boot, 500):                       # in blocks: saves RAM with 10,028 questions
        k = min(500, n_boot - i)
        means[i:i + k] = a[rng.integers(0, len(a), size=(k, len(a)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def claim_vs_published(scores: List[float], published_pct: float, n_boot: int = 10_000) -> Dict[str, Any]:
    """Rule (2)."""
    m = sum(scores) / len(scores)
    lo, hi = bootstrap_ci(scores, n_boot=n_boot)
    if 100 * lo > published_pct:
        verdict = "CAO HƠN số công bố"
    elif 100 * hi < published_pct:
        verdict = "THẤP HƠN số công bố"
    else:
        verdict = "KHÔNG PHÂN BIỆT ĐƯỢC"
    return {"ours_pct": round(100 * m, 2), "ours_ci95_pct": [round(100 * lo, 2), round(100 * hi, 2)],
            "published_pct": published_pct, "diff_points": round(100 * m - published_pct, 2), "n": len(scores),
            "verdict": verdict}


def table7_report(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    sc = per_sample_scores(records)
    em = consistency_vs_paper(sc["em"], TABLE7_QWENVL7B["em"], TABLE7_QWENVL7B["n"])
    f1 = consistency_vs_paper(sc["f1"], TABLE7_QWENVL7B["f1"], TABLE7_QWENVL7B["n"])
    both = em["verdict"].startswith("NHẤT QUÁN") and f1["verdict"].startswith("NHẤT QUÁN")
    return {"reference": TABLE7_QWENVL7B, "source": PAPER_SOURCE, "EM": em, "F1": f1,
            "rule": "nhất quán nếu |z| <= 1,96 cho CẢ EM và F1 (z tính cả sai số 100 câu của paper)",
            "verdict": "NHẤT QUÁN với Table 7 (trong phạm vi sai số 100 câu)" if both else "LỆCH so với Table 7"}


def vitextblip2_report(records: List[Dict[str, Any]], n_boot: int = 10_000) -> Dict[str, Any]:
    sc = per_sample_scores(records)
    return {"reference": TABLE6_VITEXTBLIP2, "source": PAPER_SOURCE,
            "EM": claim_vs_published(sc["em"], TABLE6_VITEXTBLIP2["em"], n_boot),
            "F1": claim_vs_published(sc["f1"], TABLE6_VITEXTBLIP2["f1"], n_boot),
            "rule": "CAO HƠN nếu cận dưới CI95 bootstrap > số công bố (xét riêng EM và F1)"}


def _selftest() -> None:
    # (1) 2,000 questions EM = 28.8% vs paper 28.0% on 100 questions -> consistent; MDE about 9 points
    sc = [1.0] * 576 + [0.0] * 1424
    r = consistency_vs_paper(sc, 28.0, 100)
    assert r["ours_pct"] == 28.8 and r["verdict"].startswith("NHẤT QUÁN"), r
    assert 8.5 < r["min_detectable_diff_points"] < 9.5, r
    assert r["paper_ci95_pct"][0] < 20 and r["paper_ci95_pct"][1] > 36, r
    # EM 45% -> 17-point gap -> MISMATCH
    assert consistency_vs_paper([1.0] * 900 + [0.0] * 1100, 28.0, 100)["verdict"].startswith("LỆCH")
    # (2) 10,028 questions EM 30% vs 25.48 -> HIGHER; 25.6% -> indistinguishable; 20% -> LOWER
    for k, want in [(3008, "CAO HƠN"), (2567, "KHÔNG PHÂN BIỆT"), (2006, "THẤP HƠN")]:
        got = claim_vs_published([1.0] * k + [0.0] * (10028 - k), 25.48, n_boot=2000)["verdict"]
        assert got.startswith(want), (k, got)
    # the full report runs on the prediction records
    recs = [{"prediction": "Hà Nội", "answers": ["hà nội"]}, {"prediction": "chợ lớn", "answers": ["chợ"]},
            {"prediction": "x", "answers": ["y"]}] * 40
    t7 = table7_report(recs)
    assert t7["EM"]["ours_pct"] == 33.33 and abs(t7["F1"]["ours_pct"] - 55.56) < 0.01, t7
    assert set(vitextblip2_report(recs, n_boot=500)) >= {"EM", "F1", "rule"}
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare the team's results with the published figures of the ViTextVQA paper, accounting for error margins.")
    ap.add_argument("--run", help="Run folder with predictions.json")
    ap.add_argument("--mode", choices=["table7", "vitextblip2"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    if not a.run or not a.mode:
        ap.error("--run and --mode are required (unless --selftest)")
    recs = json.load(open(os.path.join(a.run, "predictions.json"), encoding="utf-8"))
    res = table7_report(recs) if a.mode == "table7" else vitextblip2_report(recs)
    res["run"] = a.run.replace("\\", "/")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("Ghi ->", a.out)


if __name__ == "__main__":
    main()
