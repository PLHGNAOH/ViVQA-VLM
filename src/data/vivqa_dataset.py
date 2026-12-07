"""
vivqa_dataset.py — Loads & NORMALISES ViVQA / ViTextVQA data into one unified schema.

WHY THIS MODULE IS NEEDED:
    ViVQA (Tran et al., PACLIC 2021) and ViTextVQA use DIFFERENT file formats
    (field names, how images are referenced...). Instead of making the eval/train code depend on
    each format, everything is normalised into 1 "canonical sample":

        {
          "question_id": str,
          "question":    str,
          "answers":     List[str],   # ALWAYS a list (the metric needs a list of correct answers)
          "image_path":  str,         # FULL image path, ready to open
          "question_type": str        # used for error analysis; "unknown" if missing
        }

    As a result, switching datasets only requires changing 'field_map' in the config — no eval code changes.

IMPORTANT NOTE:
    This is NOT the ViVQA-X dataset of the old repo. This is the ViVQA/ViTextVQA required by the project brief (PDF).
    Step 3 extends this loader to attach the OCR cache for ViTextVQA.
"""
from __future__ import annotations
import os
import json
from typing import List, Dict, Optional, Any


# Default field-name mapping. Override via config if the dataset file uses different names.
DEFAULT_FIELD_MAP = {
    "question_id": "question_id",
    "question": "question",
    "answer": "answer",        # single-answer field (string)
    "answers": "answers",      # multi-answer field (list) — preferred if present
    "image": "image",          # image name/path
    "question_type": "question_type",
}


def _extract_answers(item: Dict[str, Any], fmap: Dict[str, str]) -> List[str]:
    """
    Extract the list of gold answers from one record, accepting several formats:
        - 'answers': ["a", "b"]                    (list of strings)
        - 'answers': [{"answer": "a"}, ...]        (list of dicts, VQA v2 style)
        - 'answer':  "a"                            (single string)
    Returns a list of strings (empty ones dropped). No text normalisation here — the metric handles it.
    """
    out: List[str] = []
    raw_answers = item.get(fmap["answers"])
    if isinstance(raw_answers, list):
        for a in raw_answers:
            if isinstance(a, dict):
                a = a.get("answer", "")
            if isinstance(a, str) and a.strip():
                out.append(a.strip())
    # Supplement/fallback: single answer field
    single = item.get(fmap["answer"])
    if isinstance(single, str) and single.strip():
        out.append(single.strip())
    return out or [""]   # always return at least 1 element so the metric never divides by 0


def _resolve_image_path(item: Dict[str, Any], fmap: Dict[str, str],
                        image_dir: str, image_pattern: Optional[str]) -> str:
    """
    Build the full image path.
        - If 'image' is already a file name (with an image extension) -> join with image_dir.
        - If it is only an image_id (number) and image_pattern is given -> format with the pattern.
          E.g. ViVQA uses COCO images: image_pattern = "COCO_val2014_{:012d}.jpg".
    """
    val = item.get(fmap["image"], "")
    val_str = str(val)
    has_ext = val_str.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    if not has_ext and image_pattern:
        try:
            val_str = image_pattern.format(int(val))
        except (ValueError, TypeError):
            val_str = image_pattern.format(val)
    return os.path.join(image_dir, val_str)


def load_vivqa(
    data_path: str,
    image_dir: str,
    field_map: Optional[Dict[str, str]] = None,
    image_pattern: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load the dataset JSON file and return a list of 'standard samples'.

    Args:
        data_path: path of the JSON file (a list of records, or {"data": [...]},
                   or {id: record}).
        image_dir: folder containing the images.
        field_map: overrides DEFAULT_FIELD_MAP if the field names differ.
        image_pattern: image name pattern when the dataset only gives image_id (e.g. COCO).
        max_samples: limit on the number of samples (for a quick smoke test); None = all.

    Returns:
        List[dict] in the standard schema (see the docstring at the top of the file).
    """
    fmap = {**DEFAULT_FIELD_MAP, **(field_map or {})}

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Normalise to a list of records regardless of the source format
    if isinstance(raw, dict):
        records = raw["data"] if isinstance(raw.get("data"), list) else list(raw.values())
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError("Unsupported JSON structure (list or dict required).")

    samples: List[Dict[str, Any]] = []
    for idx, item in enumerate(records):
        if max_samples is not None and idx >= max_samples:
            break
        samples.append({
            "question_id": str(item.get(fmap["question_id"], idx)),
            "question": str(item.get(fmap["question"], "")).strip(),
            "answers": _extract_answers(item, fmap),
            "image_path": _resolve_image_path(item, fmap, image_dir, image_pattern),
            "question_type": str(item.get(fmap["question_type"], "unknown")),
        })
    return samples


# --- Smoke test with synthetic data (no real dataset needed) ---
if __name__ == "__main__":
    import tempfile
    demo = [
        {"question_id": "1", "question": "Con vật trong ảnh là gì?",
         "answer": "con mèo", "image": "000000001.jpg", "question_type": "what"},
        {"question_id": "2", "question": "Có mấy người?",
         "answers": ["2", "hai"], "image": 262284, "question_type": "counting"},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(demo, tf, ensure_ascii=False)
        tmp = tf.name
    out = load_vivqa(tmp, image_dir="data/vivqa/images",
                     image_pattern="COCO_val2014_{:012d}.jpg")
    for s in out:
        print(s)
