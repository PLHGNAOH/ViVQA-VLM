"""
ocr_coverage.py — Measures OCR cache quality WITHOUT ground-truth text labels (W08, step 4).

PROBLEM: ViTextVQA has no OCR labels (position + content of the real text), so CER/WER of PaddleOCR or VietOCR
cannot be computed. What we need to know, however, is: does OCR BRING THE ANSWER into the prompt?

PROXY MEASURES, computed per question against the gold answer:
  answer_in_ocr        the (normalised) gold answer appears as a WHOLE PHRASE in the image's OCR text
                       -> upper bound on the benefit of OCR-enhanced prompting.
  answer_in_ocr_capped as above but after truncation to max_chars (exactly what enters the prompt)
                       -> the difference = what is lost to truncation.
  answer_in_ocr_nodiac as above but with diacritics REMOVED on both sides
                       -> difference from answer_in_ocr = OCR that "reads the letters but gets the tone marks wrong".
  token_recall         share of answer words present in the OCR word set (softer, catches near-correct readings).
Two backends are compared on the SAME questions: exact McNemar on answer_in_ocr (paired).

NOTE: these are DIAGNOSTIC measures only. The official backend selection rule uses the EM of B1 + OCR on dev300
(docs/W08/README.md). Normalisation here does NOT map numbers / remove the "màu" prefix as EM's normalize_vi does,
because we look for the answer inside a long text, not compare two short strings.

Run:
  python -m src.eval.ocr_coverage --data <dev_subset300_seed42.json> \
      --caches <ocr/paddleocr.json> <ocr/paddledet_vietocr.json> --out <dir>/ocr_coverage.json
Offline test:
  python -m src.eval.ocr_coverage --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional

from src.data.ocr import OCR_DEFAULTS, lines_to_texts, load_ocr_cache
from src.eval.compare_runs import mcnemar_exact_p


def norm(text: str) -> str:
    """NFC, lowercase, punctuation -> spaces, collapse whitespace. KEEPS tone marks."""
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def strip_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics (including đ -> d)."""
    t = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", "".join(ch for ch in t if unicodedata.category(ch) != "Mn"))


def contains_phrase(hay: str, needle: str) -> bool:
    """needle is a whole PHRASE inside hay (no partial-word match: 'an' does not match inside 'bán')."""
    return bool(needle) and f" {needle} " in f" {hay} "


def _answers(r: Dict[str, Any]) -> List[str]:
    a = r.get("answers") or r.get("answer") or []
    return [str(x) for x in (a if isinstance(a, list) else [a]) if str(x).strip()]


def coverage(records: List[Dict[str, Any]], cache: Dict[str, Any], max_chars: Optional[int]) -> Dict[str, Any]:
    imgs = cache["images"]
    per_q: List[int] = []
    capped = nodiac = 0
    recalls: List[float] = []
    missing = sorted({str(r["image"]) for r in records if str(r["image"]) not in imgs})
    if missing:
        raise KeyError(f"{len(missing)} images are not in the {cache.get('backend')} cache yet, e.g. {missing[:3]}")
    for r in records:
        e = imgs[str(r["image"])]
        full = norm(" ".join(ln["text"] for ln in e.get("lines", [])))
        cap = norm(" ".join(lines_to_texts(e, max_chars)[0]))
        golds = [norm(a) for a in _answers(r)]
        hit = any(contains_phrase(full, g) for g in golds)
        per_q.append(int(hit))
        capped += any(contains_phrase(cap, g) for g in golds)
        nodiac += any(contains_phrase(strip_diacritics(full), strip_diacritics(g)) for g in golds)
        toks = set(full.split())
        recalls.append(max((sum(t in toks for t in g.split()) / len(g.split()) for g in golds if g), default=0.0))
    uniq = sorted({str(r["image"]) for r in records})
    lines = [imgs[k].get("lines", []) for k in uniq]
    confs = [ln["conf"] for ls in lines for ln in ls if ln.get("conf") is not None]
    n = max(len(records), 1)
    t = cache.get("timing") or {}
    return {
        "backend": cache.get("backend"), "engine": cache.get("engine_info"),
        "n_questions": len(records), "n_images": len(uniq),
        "pct_images_with_text": round(100 * sum(bool(ls) for ls in lines) / max(len(uniq), 1), 2),
        "n_ocr_errors": sum(1 for k in uniq if imgs[k].get("error")),
        "mean_lines_per_image": round(sum(len(ls) for ls in lines) / max(len(uniq), 1), 2),
        "mean_chars_per_image": round(sum(len(ln["text"]) for ls in lines for ln in ls) / max(len(uniq), 1), 1),
        "mean_conf": round(sum(confs) / len(confs), 4) if confs else None,
        "answer_in_ocr_pct": round(100 * sum(per_q) / n, 2),
        "answer_in_ocr_capped_pct": round(100 * capped / n, 2),
        "answer_in_ocr_nodiac_pct": round(100 * nodiac / n, 2),
        "token_recall_mean": round(sum(recalls) / n, 4),
        "max_chars": max_chars,
        "sec_per_image_cache": round(t.get("sec", 0.0) / t["images"], 3) if t.get("images") else None,
        "_hits": per_q,
    }


def compare(records: List[Dict[str, Any]], cache_paths: List[str], max_chars: Optional[int]) -> Dict[str, Any]:
    res = [coverage(records, load_ocr_cache(p), max_chars) for p in cache_paths]
    out: Dict[str, Any] = {"what": "Chỉ số thay thế chất lượng OCR (không cần nhãn chữ thật): đáp án gold có nằm trong văn bản OCR không",
                           "rule_note": "CHẨN ĐOÁN, không phải luật chọn backend (luật: EM của B1+OCR trên dev300)",
                           "backends": []}
    for p, r in zip(cache_paths, res):
        out["backends"].append({"cache_file": os.path.basename(p), **{k: v for k, v in r.items() if k != "_hits"}})
    if len(res) == 2:
        a, b = res[0]["_hits"], res[1]["_hits"]
        only_a = sum(x and not y for x, y in zip(a, b))
        only_b = sum(y and not x for x, y in zip(a, b))
        out["paired_answer_in_ocr"] = {"a": res[0]["backend"], "b": res[1]["backend"], "n": len(a),
                                       "only_a": only_a, "only_b": only_b,
                                       "mcnemar_p": mcnemar_exact_p(only_a, only_b),
                                       "mcnemar_test": "exact binomial, two-sided"}
    return out


def _print_table(out: Dict[str, Any]) -> None:
    cols = [("backend", "backend"), ("n_images", "ảnh"), ("pct_images_with_text", "% ảnh có chữ"),
            ("mean_lines_per_image", "dòng/ảnh"), ("mean_conf", "conf TB"), ("answer_in_ocr_pct", "đáp án∈OCR %"),
            ("answer_in_ocr_capped_pct", "…sau cắt %"), ("answer_in_ocr_nodiac_pct", "…bỏ dấu %"),
            ("token_recall_mean", "token recall"), ("sec_per_image_cache", "s/ảnh")]
    print(" | ".join(h for _, h in cols))
    for b in out["backends"]:
        print(" | ".join(str(b.get(k)) for k, _ in cols))
    if "paired_answer_in_ocr" in out:
        p = out["paired_answer_in_ocr"]
        print(f"Paired: only {p['a']} contains the answer = {p['only_a']} | only {p['b']} = {p['only_b']} | McNemar p = {p['mcnemar_p']:.3g}")


def _selftest() -> None:
    import tempfile
    assert norm(" Cấm  đỗ-xe! ") == "cấm đỗ xe"
    assert strip_diacritics("Đường Lê Lợi") == "Duong Le Loi"
    assert contains_phrase("bán bánh mì", "bánh mì") and not contains_phrase("bán bánh mì", "an")
    from src.data.ocr import CACHE_FORMAT, save_ocr_cache
    recs = [{"question_id": "q1", "image": "1.jpg", "answers": ["Vinmart"]},
            {"question_id": "q2", "image": "2.jpg", "answers": ["hà nội"]},
            {"question_id": "q3", "image": "3.jpg", "answers": ["khai trương"]},
            {"question_id": "q4", "image": "4.jpg", "answers": ["50"]}]

    def cache(backend, d):
        return {"format": CACHE_FORMAT, "backend": backend, "engine_info": {}, "timing": {"images": 4, "sec": 2.0},
                "images": {k: {"lines": [{"text": t, "conf": 0.9} for t in v]} for k, v in d.items()}}
    a = cache("A", {"1.jpg": ["VINMART", "siêu thị"], "2.jpg": ["Ha Noi"], "3.jpg": ["x" * 700, "khai trương"], "4.jpg": []})
    b = cache("B", {"1.jpg": ["vinmart"], "2.jpg": ["Hà Nội"], "3.jpg": ["khai trương"], "4.jpg": ["giảm 50%"]})
    ra = coverage(recs, a, 600)
    assert ra["answer_in_ocr_pct"] == 50.0, ra            # q1 (upper/lower case) + q3; q2 wrong diacritics; q4 has no text
    assert ra["answer_in_ocr_capped_pct"] == 25.0, ra     # q3 is cut off (a 700-character line comes first)
    assert ra["answer_in_ocr_nodiac_pct"] == 75.0, ra     # diacritics removed -> q2 matches
    assert ra["pct_images_with_text"] == 75.0 and ra["sec_per_image_cache"] == 0.5
    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "A.json"), os.path.join(td, "B.json")
        save_ocr_cache(a, pa)
        save_ocr_cache(b, pb)
        out = compare(recs, [pa, pb], 600)
        p = out["paired_answer_in_ocr"]
        assert (p["only_a"], p["only_b"]) == (0, 2) and out["backends"][1]["answer_in_ocr_pct"] == 100.0, out
        assert "_hits" not in out["backends"][0]
        try:
            coverage(recs + [{"question_id": "q5", "image": "9.jpg", "answers": ["a"]}], a, 600)
            raise AssertionError("image missing from the cache not blocked")
        except KeyError:
            pass
    print("ocr_coverage SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Proxy metric of OCR cache quality (is the answer in the OCR?)")
    ap.add_argument("--data", nargs="+", help="Data files (json) — merged")
    ap.add_argument("--caches", nargs="+", help="1 or 2 OCR caches to compare")
    ap.add_argument("--max_chars", type=int, default=OCR_DEFAULTS["max_chars"])
    ap.add_argument("--out", default=None, help="Write the JSON result to this file")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    if not a.data or not a.caches:
        ap.error("--data and --caches are required")
    recs: List[Dict[str, Any]] = []
    for f in a.data:
        with open(f, encoding="utf-8") as fp:
            recs += json.load(fp)
    out = compare(recs, a.caches, a.max_chars)
    out["data_files"] = [os.path.basename(f) for f in a.data]
    _print_table(out)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(out, fp, ensure_ascii=False, indent=2)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
