"""
metrics.py — The MAIN EVALUATION metrics of ViVQA-VLM.

As required by the project brief (section "Experimental Evaluation"):
    - Primary metrics: Exact Match (EM), VQA Accuracy, ANLS.
    - BLEU/CIDEr are NOT primary (only secondary indicators for free-form answers).

Why written from scratch instead of reusing metrics.py from the old ViVQA-X repo?
    - The old repo measured BLEU/METEOR/CIDEr/SPICE/BERTScore for generating long EXPLANATIONS.
    - Our capstone measures the CORRECTNESS of (short) ANSWERS + reading text in images (ANLS).
    => Different task, different metrics. This module is entirely new and does not depend on
       pycocoevalcap (which needs Java and is very hard to install on Windows/Colab).

Design: every function takes (pred: str, gts: List[str]) and returns a float in [0, 1].
'gts' is the LIST of acceptable gold answers (ground truths). If the dataset has only
1 answer, the list has 1 element — the formulas still hold.
"""
from __future__ import annotations
import re
import unicodedata
from collections import Counter
from typing import List, Dict, Callable


# =============================================================================
# 1) VIETNAMESE TEXT NORMALISATION
# -----------------------------------------------------------------------------
# This layer is applied SYMMETRICALLY to pred and gold. It only merges SPELLINGS WITH THE SAME MEANING
# (upper/lower case, prefix "màu ", single numbers word <-> digit).
# NO colour aliases. NO replacement of numbers inside multi-word answers.
# Near matches (e.g. "xanh lá cây" vs "xanh lá") are left to ANLS — EM stays strict.
# =============================================================================

# Type-indicating prefix words — removed ONLY at the START of the string (after lowercasing + collapsing spaces).
_TYPE_PREFIXES = ("màu ",)

# Numbers 0..20 and round tens 30,40,...,100: both words and digits map to the SAME form (digits).
# Used ONLY when the WHOLE string (after prefix+strip) matches a key — including 2-word phrases
# such as "mười một" (eleven). Number tokens inside long sentences are not replaced.
_NUMBER_WORD_TO_DIGIT: Dict[str, str] = {
    "không": "0",
    "một": "1",
    "hai": "2",
    "ba": "3",
    "bốn": "4",
    "tư": "4",
    "năm": "5",
    "lăm": "5",
    "sáu": "6",
    "bảy": "7",
    "tám": "8",
    "chín": "9",
    "mười": "10",
    "mười một": "11",
    "mười hai": "12",
    "mười ba": "13",
    "mười bốn": "14",
    "mười lăm": "15",
    "mười sáu": "16",
    "mười bảy": "17",
    "mười tám": "18",
    "mười chín": "19",
    "hai mươi": "20",
    "ba mươi": "30",
    "bốn mươi": "40",
    "năm mươi": "50",
    "sáu mươi": "60",
    "bảy mươi": "70",
    "tám mươi": "80",
    "chín mươi": "90",
    "một trăm": "100",
    "trăm": "100",
}
# Digits are also valid keys → kept as they are (both directions map to the digit).
for _d in list(_NUMBER_WORD_TO_DIGIT.values()):
    _NUMBER_WORD_TO_DIGIT.setdefault(_d, _d)


def _strip_type_prefix(text: str) -> str:
    """Strip a classifier-word prefix at the START of the string (e.g. 'màu đỏ' → 'đỏ'); untouched if it appears in the middle."""
    for prefix in _TYPE_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def _canonical_number(token: str) -> str:
    """Map 1 number token/phrase (whole string) to digits; anything that is not a standalone number is kept unchanged."""
    return _NUMBER_WORD_TO_DIGIT.get(token, token)


def normalize_vi(text: str) -> str:
    """
    Normalise one string before matching (applied symmetrically to pred and gold).

    Steps:
        - unicode NFC: combine characters + diacritics into one consistent code point.
        - lower case (.lower): "Đỏ" → "đỏ" BEFORE any matching.
        - remove punctuation BUT KEEP Vietnamese tone marks.
        - collapse extra whitespace.
        - remove the prefix "màu " (colour) at the START of the string ("màu đỏ" → "đỏ").
        - if the WHOLE remaining string is a single number (0..20 or round tens
          30..100, in words or digits) map it to digits. Numbers inside sentences are untouched
          (avoids "chụp năm nào" → "chụp 5 nào").

    No colour aliases: "xanh lá cây" ≠ "xanh lá" under EM; ANLS handles near matches.

    NOTE: we do NOT remove Vietnamese diacritics. "con mèo" != "con meo".
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.lower().strip()  # "Đỏ" → "đỏ" before any matching
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()                # collapse spaces
    text = _strip_type_prefix(text)
    text = _canonical_number(text)  # no-op unless the whole string is a number
    return text


# =============================================================================
# 2) EXACT MATCH (EM)
# =============================================================================
def exact_match(pred: str, gts: List[str]) -> float:
    """
    EM = 1.0 if the answer (after normalisation) EXACTLY MATCHES at least 1 gold answer,
    otherwise 0.0. This is the strictest metric.
    """
    p = normalize_vi(pred)
    return 1.0 if p in {normalize_vi(g) for g in gts} else 0.0


# =============================================================================
# 3) VQA ACCURACY (VQA v2-style soft accuracy)
# =============================================================================
def vqa_accuracy(pred: str, gts: List[str]) -> float:
    """
    Original VQA formula: acc = min(#agreeing_annotators / 3, 1.0).

    Meaning: if >= 3 annotators gave the same answer and the model predicts it -> maximum score 1.0.
    More "lenient" than EM by nature: it accepts that different people may answer differently.

    When the dataset has only 1 answer per question (like the original ViVQA): the gts list has 1 element,
    and min(1/3,1)=0.33 for a hit — a bit low. Therefore, when there is only 1 GT, a hit
    counts as 1.0 (consistent with EM). The eval team should STATE this convention in the report.
    """
    p = normalize_vi(pred)
    norm_gts = [normalize_vi(g) for g in gts]
    matches = sum(1 for g in norm_gts if g == p)
    if len(norm_gts) <= 1:                     # single-answer dataset -> reduces to correct/incorrect
        return 1.0 if matches >= 1 else 0.0
    return min(matches / 3.0, 1.0)             # multi-annotator dataset -> soft accuracy


# =============================================================================
# 4) ANLS (Average Normalized Levenshtein Similarity)
# =============================================================================
def _levenshtein(a: str, b: str) -> int:
    """
    Pure-Python edit distance — no external library needed.
    Uses single-row dynamic programming to save memory.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1,        # delete
                           cur[j - 1] + 1,      # insert
                           prev[j - 1] + cost)) # thay
        prev = cur
    return prev[-1]


def anls(pred: str, gts: List[str], threshold: float = 0.5) -> float:
    """
    ANLS = normalised string similarity, especially suited to ViTextVQA (reading text in
    images) because it gives partial credit when the OCR/answer is only a FEW CHARACTERS OFF
    (e.g. one missing diacritic).

    For each gold answer g:
        NL(pred,g) = 1 - edit_distance(pred,g) / max(len(pred), len(g))
    Take the best value over all gts. If < threshold (default 0.5) -> score 0
    (treated as completely wrong). This follows the ANLS definition of the TextVQA benchmarks.
    """
    p = normalize_vi(pred)
    best = 0.0
    for g in gts:
        g = normalize_vi(g)
        denom = max(len(p), len(g))
        nl = 1.0 - _levenshtein(p, g) / denom if denom > 0 else 0.0
        best = max(best, nl)
    return best if best >= threshold else 0.0


# =============================================================================
# 5) TOKEN-F1 (SECONDARY metric — to compare with the numbers published in the ViTextVQA paper)
# =============================================================================
def _token_f1_single(pred_norm: str, gold_norm: str) -> float:
    """Bag-of-tokens F1 (SQuAD style) between 2 ALREADY normalised strings."""
    p_tok, g_tok = pred_norm.split(), gold_norm.split()
    if not p_tok and not g_tok:
        return 1.0
    if not p_tok or not g_tok:
        return 0.0
    common = sum((Counter(p_tok) & Counter(g_tok)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p_tok), common / len(g_tok)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, gts: List[str]) -> float:
    """
    Token-F1 = word overlap between the answer and the gold answer (partial credit by WORD,
    whereas ANLS gives partial credit by CHARACTER). Take the best value over all gold answers.

    Uses the same normalize_vi as EM/ANLS (tone marks kept). This is a SECONDARY metric, only used to
    place results next to the F1 numbers published in the ViTextVQA paper (Nguyen et al., 2025);
    it does not replace EM / VQA-Acc / ANLS.
    """
    p = normalize_vi(pred)
    return max((_token_f1_single(p, normalize_vi(g)) for g in gts), default=0.0)


# =============================================================================
# 6) AGGREGATE OVER THE WHOLE TEST SET
# =============================================================================
# Allows each metric to be switched on/off via config. Uniform signature (pred, gts, **kw).
_METRIC_FUNCS: Dict[str, Callable] = {
    "exact_match": lambda p, g, **kw: exact_match(p, g),
    "vqa_accuracy": lambda p, g, **kw: vqa_accuracy(p, g),
    "anls": lambda p, g, **kw: anls(p, g, threshold=kw.get("anls_threshold", 0.5)),
    "token_f1": lambda p, g, **kw: token_f1(p, g),
}


def evaluate_predictions(
    predictions: List[str],
    references: List[List[str]],
    metric_names: List[str] = ("exact_match", "vqa_accuracy", "anls"),
    anls_threshold: float = 0.5,
    question_types: List[str] | None = None,
) -> Dict[str, float]:
    """
    Compute the average score over the whole set and (optionally) split by question type.

    Args:
        predictions: list of model answers, each element is 1 string.
        references:  parallel list, each element is a LIST of gold answers.
        metric_names: which metrics to compute (keys of _METRIC_FUNCS).
        anls_threshold: threshold for ANLS.
        question_types: (optional) question-type labels for the ERROR ANALYSIS
                        required by the project brief (yes/no, counting, text-reading, reasoning).

    Returns:
        dict {metric: average_score}, plus keys "{metric}__{qtype}" when
        question_types is given.
    """
    assert len(predictions) == len(references), "pred and ref must have the same length"

    n = len(predictions)
    totals = {m: 0.0 for m in metric_names}
    # Aggregate scores by question type -> for error analysis
    by_type: Dict[str, Dict[str, float]] = {}
    by_type_count: Dict[str, int] = {}

    for i in range(n):
        pred, gts = predictions[i], references[i]
        qtype = question_types[i] if question_types else None
        if qtype is not None:
            by_type.setdefault(qtype, {m: 0.0 for m in metric_names})
            by_type_count[qtype] = by_type_count.get(qtype, 0) + 1
        for m in metric_names:
            score = _METRIC_FUNCS[m](pred, gts, anls_threshold=anls_threshold)
            totals[m] += score
            if qtype is not None:
                by_type[qtype][m] += score

    results = {m: (totals[m] / n if n else 0.0) for m in metric_names}
    # Add per-question-type scores
    for qtype, sums in by_type.items():
        c = by_type_count[qtype]
        for m in metric_names:
            results[f"{m}__{qtype}"] = sums[m] / c if c else 0.0
    return results


# --- Quick smoke test: run `python -m src.eval.metrics` to check the logic ---
if __name__ == "__main__":
    # Strict EM: MATCH only when the meaning is the same after NFC/lower/prefix/single-number.
    must_em_1 = [
        ("Đỏ", "màu đỏ"),
        ("2", "hai"),
        ("mười một", "11"),
    ]
    must_em_0 = [
        ("màu vàng", "phòng"),
        ("xanh lá cây", "màu xanh lá"),
        ("con ngựa nhỏ", "con ngựa"),
        ("chụp năm nào", "chụp 5 nào"),  # do not change numbers inside sentences
    ]
    must_anls_ge_half = [
        ("xanh lá cây", "màu xanh lá"),
        ("con ngựa nhỏ", "con ngựa"),
    ]

    for pred, gold in must_em_1:
        em = exact_match(pred, [gold])
        assert em == 1.0, (
            f"EXPECT EM=1: {pred!r} vs {gold!r} -> {em} "
            f"(norm={normalize_vi(pred)!r}/{normalize_vi(gold)!r})"
        )
        print(f"EM=1  {pred!r:22s} ~ {gold!r:22s}  norm={normalize_vi(pred)!r}")

    for pred, gold in must_em_0:
        em = exact_match(pred, [gold])
        assert em == 0.0, f"EXPECT EM=0: {pred!r} vs {gold!r} -> {em}"
        print(f"EM=0  {pred!r:22s} / {gold!r:22s}")

    for pred, gold in must_anls_ge_half:
        em = exact_match(pred, [gold])
        nl = anls(pred, [gold])
        assert em == 0.0 and nl >= 0.5, (
            f"EXPECT EM=0 ANLS>=0.5: {pred!r} vs {gold!r} -> EM={em} ANLS={nl}"
        )
        print(f"ANLS  {pred!r:22s} / {gold!r:22s}  EM={em:.0f} ANLS={nl:.3f}")

    # Token-F1: partial credit by WORD (secondary metric)
    assert token_f1("con mèo", ["con mèo"]) == 1.0
    assert abs(token_f1("con ngựa nhỏ", ["con ngựa"]) - 0.8) < 1e-9      # P=2/3, R=1 -> 0.8
    assert token_f1("Màu đỏ", ["đỏ"]) == 1.0                              # same normalize_vi as EM
    assert token_f1("xanh", ["đỏ", "vàng"]) == 0.0
    assert token_f1("", [""]) == 1.0 and token_f1("", ["đỏ"]) == 0.0
    assert abs(token_f1("a b", ["b c", "a b c"]) - 0.8) < 1e-9            # take the max over the answers
    print("token_f1 OK")

    preds = ["con mèo", "hai người", "biển báo dừng lại"]
    refs = [["con mèo", "mèo"], ["2 người", "hai người"], ["dừng lại"]]
    qtypes = ["what", "counting", "text-reading"]
    out = evaluate_predictions(preds, refs, question_types=qtypes,
                               metric_names=("exact_match", "vqa_accuracy", "anls", "token_f1"))
    for k, v in out.items():
        print(f"{k:35s} = {v:.3f}")
