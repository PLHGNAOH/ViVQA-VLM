"""
answer_format.py — Separates "answer FORMAT" errors from "READING/UNDERSTANDING" errors.

Problem: EM marks an answer wrong even when the model reads the text correctly but answers at length ("Lịch tết năm 2021" vs gold "2021").
W07 R1 showed that Qwen2-VL-7B trails Qwen2.5-VL-3B by 12 EM points mainly because of long answers. On the same predictions
this script measures:
    words          average number of words per answer (after normalize_vi) and % of answers > 3 words
    exact_match    EM as in the pipeline
    containment    % of answers that contain a (normalised) gold answer as a WHOLE PHRASE
    contain_not_em % of answers that "contain the right answer but still fail EM" = the loss due to format
Paired comparison of containment between 2 runs: exact McNemar (same function as compare_runs).
Automatic error buckets (error_buckets) for EM-wrong answers, in priority order:
    tone       differs only in tone marks (matches gold without diacritics)   -> a Vietnamese-specific challenge
    truncated  the answer is a phrase contained in gold (missing words)
    extended   gold is a phrase contained in the answer (extra words)
    near_miss  off by <= 2 characters (Levenshtein) — usually a misread letter/digit; on ViVQA often a miscount ("năm"/"tám")
    other      wrong content/region -> needs manual review to isolate hallucination

Limitation (stated in the report): containment is a lenient DIAGNOSTIC measure — very long answers can
"contain" a short answer by chance; it does not replace EM/ANLS.

Run:    python -m src.eval.answer_format --run B1=experiments/<run_b1> --run B2=experiments/<run_b2> \
            [--pair B1,B2] [--out experiments/<dir>/answer_format.json]
Test:   python -m src.eval.answer_format --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from src.eval.metrics import exact_match, normalize_vi  # noqa: E402
from src.eval.compare_runs import mcnemar_exact_p  # noqa: E402


def n_words(text: str) -> int:
    return len(normalize_vi(text).split())


def contains_gold(pred: str, answers: List[str]) -> bool:
    """True if a (normalised) gold answer appears as a whole phrase (word-boundary match) in the answer."""
    p = f" {normalize_vi(pred)} "
    return any(f" {g} " in p for g in (normalize_vi(a) for a in answers) if g)


def per_sample(records: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    em = [exact_match(r["prediction"], r["answers"]) for r in records]
    ct = [1.0 if contains_gold(r["prediction"], r["answers"]) else 0.0 for r in records]
    return {"em": em, "contain": ct, "words": [n_words(r["prediction"]) for r in records]}


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    s = per_sample(records)
    n = len(records)
    return {"n": n,
            "mean_words": round(sum(s["words"]) / n, 2),
            "pct_gt3_words": round(100 * sum(w > 3 for w in s["words"]) / n, 2),
            "EM_pct": round(100 * sum(s["em"]) / n, 2),
            "containment_pct": round(100 * sum(s["contain"]) / n, 2),
            "contain_not_em_pct": round(100 * sum(c and not e for c, e in zip(s["contain"], s["em"])) / n, 2)}


def _strip_tones(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFD", text)
    return "".join(c for c in t if unicodedata.category(c) != "Mn").replace("đ", "d")


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


BUCKETS = ["tone", "truncated", "extended", "near_miss", "other"]


def error_bucket(pred: str, answers: List[str]) -> str:
    """Error group of ONE question with wrong EM (see the docstring at the top of the file)."""
    p = normalize_vi(pred)
    gs = [normalize_vi(a) for a in answers if normalize_vi(a)]
    if any(_strip_tones(p) == _strip_tones(g) for g in gs):
        return "tone"
    if p and any(f" {p} " in f" {g} " for g in gs):
        return "truncated"
    if any(f" {g} " in f" {p} " for g in gs):
        return "extended"
    if any(_levenshtein(p, g) <= 2 for g in gs):
        return "near_miss"
    return "other"


def error_buckets(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    errs = [r for r in records if not exact_match(r["prediction"], r["answers"])]
    counts = {b: 0 for b in BUCKETS}
    for r in errs:
        counts[error_bucket(r["prediction"], r["answers"])] += 1
    n = max(len(errs), 1)
    return {"n_errors": len(errs), "counts": counts, "pct": {b: round(100 * c / n, 1) for b, c in counts.items()}}


def gold_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    w = [n_words(r["answers"][0]) for r in records]
    return {"mean_words": round(sum(w) / len(w), 2), "pct_gt3_words": round(100 * sum(x > 3 for x in w) / len(w), 2)}


def paired_containment(rec_a: List[Dict[str, Any]], rec_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    if [r["question_id"] for r in rec_a] != [r["question_id"] for r in rec_b]:
        raise ValueError("the two runs do not have the same question_id list in the same order")
    ca, cb = per_sample(rec_a)["contain"], per_sample(rec_b)["contain"]
    b = sum(1 for x, y in zip(ca, cb) if x and not y)
    c = sum(1 for x, y in zip(ca, cb) if y and not x)
    return {"only_a": b, "only_b": c, "mcnemar_p": mcnemar_exact_p(b, c),
            "delta_containment_pct": round(100 * (sum(cb) - sum(ca)) / len(ca), 2)}


def _selftest() -> None:
    assert contains_gold("Lịch tết năm 2021", ["2021"]) and not contains_gold("20215", ["2021"])
    assert contains_gold('Quán phở này tên là "Phở Sưa".', ["sưa"])
    assert not contains_gold("Phở Sữa", ["sưa"]), "keeps tone marks: sữa ≠ sưa"
    assert not contains_gold("con mèo", [""]) and n_words("Màu đỏ.") == 1   # 'màu ' is removed at the start of the string
    recs_a = [{"question_id": "1", "prediction": "Lịch tết năm 2021", "answers": ["2021"]},
              {"question_id": "2", "prediction": "chó", "answers": ["mèo"]},
              {"question_id": "3", "prediction": "hà nội", "answers": ["Hà Nội"]}]
    recs_b = [dict(r, prediction=r["answers"][0]) for r in recs_a]
    sa, sb = summarize(recs_a), summarize(recs_b)
    assert sa["EM_pct"] == 33.33 and sa["containment_pct"] == 66.67 and sa["contain_not_em_pct"] == 33.33, sa
    assert sb["EM_pct"] == 100.0 and sb["contain_not_em_pct"] == 0.0
    pc = paired_containment(recs_a, recs_b)
    assert pc["only_a"] == 0 and pc["only_b"] == 1 and pc["delta_containment_pct"] == 33.33, pc
    assert gold_summary(recs_a)["mean_words"] == 1.33
    assert error_bucket("đặng việt thủy", ["đặng việt thúy"]) == "tone"
    assert error_bucket("nhân dân quận 2", ["ủy ban nhân dân quận 2"]) == "truncated"
    assert error_bucket("trường tiểu học đông thành", ["đông thành"]) == "extended"
    assert error_bucket("372 . 568 . 177", ["372 . 566 . 177"]) == "near_miss"
    assert error_bucket("an anh", ["cơ sở trường"]) == "other"
    eb = error_buckets(recs_a)
    assert eb["n_errors"] == 2 and eb["counts"]["extended"] == 1 and eb["counts"]["other"] == 1, eb
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Answer-format diagnosis (containment).")
    ap.add_argument("--run", action="append", default=[], help="LABEL=run folder (repeatable)")
    ap.add_argument("--pair", action="append", default=[], help="LABEL_A,LABEL_B for the paired containment comparison")
    ap.add_argument("--buckets", action="store_true", help="Also print the automatic error grouping for each run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    runs = dict(x.split("=", 1) for x in a.run)
    recs = {k: json.load(open(os.path.join(v, "predictions.json"), encoding="utf-8")) for k, v in runs.items()}
    first = next(iter(recs.values()))
    res = {"gold": gold_summary(first), "runs": {k: summarize(v) for k, v in recs.items()},
           "pairs": {p: paired_containment(recs[p.split(",")[0]], recs[p.split(",")[1]]) for p in a.pair},
           "paths": {k: v.replace("\\", "/") for k, v in runs.items()},
           "note": "containment là chỉ số chẩn đoán (post-hoc), không thay EM/ANLS"}
    if a.buckets:
        res["error_buckets"] = {k: error_buckets(v) for k, v in recs.items()}
    print(f"{'run':<8}{'EM':>7}{'has gold':>11}{'has≠EM':>9}{'avg w':>7}{'>3 w %':>9}")
    print(f"{'gold':<8}{'':>7}{'':>11}{'':>9}{res['gold']['mean_words']:>7}{res['gold']['pct_gt3_words']:>9}")
    for k, s in res["runs"].items():
        print(f"{k:<8}{s['EM_pct']:>7}{s['containment_pct']:>11}{s['contain_not_em_pct']:>9}"
              f"{s['mean_words']:>7}{s['pct_gt3_words']:>9}")
    for p, r in res["pairs"].items():
        print(f"{p}: contains gold A only {r['only_a']} | B only {r['only_b']} | Δ {r['delta_containment_pct']:+} points | "
              f"McNemar p = {r['mcnemar_p']:.2g}")
    for k, eb in res.get("error_buckets", {}).items():
        print(f"{k}: {eb['n_errors']} questions with wrong EM -> " + " | ".join(f"{b} {eb['pct'][b]}%" for b in BUCKETS))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("Ghi ->", a.out)


if __name__ == "__main__":
    main()
