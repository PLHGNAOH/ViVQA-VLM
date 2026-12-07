"""
prepare_vitextvqa.py — Prepares the OFFICIAL ViTextVQA dataset for ViVQA-VLM.

Official source (gated, requires accepting the conditions + HF_TOKEN):
    https://huggingface.co/datasets/minhquan6203/ViTextVQA   (licence CC BY-NC 3.0)
    ViTextVQA_train.json    35,159 questions | 11,733 images
    ViTextVQA_dev.json       5,155 questions |  1,676 images
    ViTextVQA_test_gt.json  10,028 questions |  3,353 images   <- REAL test answers
    ViTextVQA_test.json     = Kaggle submission template (answer 'your answer') -> NOT used for scoring
    ViTextVQA_images.zip    ~5.6 GB, 16,762 images

Original format (COCO-style):
    images:      [{id, filename}, ...]
    annotations: [{id, image_id, question, answers}, ...]

This module:
  1. Keeps the W4 functions (find_image_root, flatten_coco_style, flatten_coco_file) unchanged
     because the W4 notebook still imports them.
  2. Adds a CLI that prepares the official release:
       - downloads the 3 annotation files (train / dev / test_gt) into <out_dir>/_raw/
       - flattens -> <out_dir>/{train,dev,test}.json, question_id of the form "<split>_<id>"
       - checks: correct question counts, no 'your answer' left, no empty answers, no duplicate ids
       - selects a fixed test subset (default 2,000 questions, seed 42) -> saves the id list
       - (optional) uploads the image zip to <zip_dir> ONCE and unzips it into <images_dir> (/content)
       - writes prep_report.json (numbers + sha256 of the original files + commit of the HF repository)

How to run (Colab):
    import os; from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    !python -m src.data.prepare_vitextvqa --out_dir "/content/drive/MyDrive/ViVQA-VLM/data/vitextvqa_official"
Offline test (no network needed):
    python -m src.data.prepare_vitextvqa --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Constants of the official version
# --------------------------------------------------------------------------- #
REPO_ID = "minhquan6203/ViTextVQA"
SPLIT_FILES = {
    "train": "ViTextVQA_train.json",
    "dev": "ViTextVQA_dev.json",
    "test": "ViTextVQA_test_gt.json",   # real answers; do NOT use ViTextVQA_test.json
}
ZIP_NAME = "ViTextVQA_images.zip"
EXPECTED_COUNTS = {"train": 35159, "dev": 5155, "test": 10028}
EXPECTED_IMAGES_TOTAL = 16762
PLACEHOLDER_ANSWER = "your answer"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------- #
# W4 functions — signatures KEPT unchanged (the W4 notebook imports them)
# --------------------------------------------------------------------------- #
def find_image_root(root: str) -> str:
    """Actual folder containing the images (.jpg) — the zip sometimes nests one extra folder level."""
    for dirpath, _, filenames in os.walk(root):
        if any(name.lower().endswith(".jpg") for name in filenames):
            return dirpath
    return root


def flatten_coco_style(coco: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Join images <-> annotations -> a flat list (1 element per question):
        question_id, question, answers, image (file name), question_type="unknown".
    Annotations whose image_id is not in images are dropped.
    """
    images = coco.get("images") or []
    annotations = coco.get("annotations") or []
    id2file = {im["id"]: im["filename"] for im in images}

    flat: List[Dict[str, Any]] = []
    for ann in annotations:
        filename = id2file.get(ann["image_id"])
        if filename is None:
            continue
        flat.append({
            "question_id": ann["id"],
            "question": ann["question"],
            "answers": ann["answers"],
            "image": filename,
            "question_type": "unknown",
        })
    return flat


def flatten_coco_file(test_json_path: str, out_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read a COCO-style file, flatten it, optionally write JSON (a single array)."""
    with open(test_json_path, encoding="utf-8") as fp:
        coco = json.load(fp)
    if not isinstance(coco, dict):
        raise ValueError(f"Expected a COCO-style dict, got {type(coco).__name__}: {test_json_path}")
    flat = flatten_coco_style(coco)
    if out_path:
        _write_json(out_path, flat)
    return flat


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def _write_json(path: str, obj: Any, indent: Optional[int] = None) -> None:
    """Safe JSON write: write .tmp then rename (no half-written file)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


def _sha256(path: str, chunk: int = 1 << 20) -> str:
    """SHA-256 hash of a file — data-provenance evidence for the report."""
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _hf_token() -> Optional[str]:
    """Read the token from the HF_TOKEN environment variable (Colab: loaded from Secrets)."""
    return os.environ.get("HF_TOKEN") or None


# --------------------------------------------------------------------------- #
# Step 1 — download annotations
# --------------------------------------------------------------------------- #
def download_annotations(raw_dir: str, repo_id: str = REPO_ID) -> Dict[str, str]:
    """Download the 3 annotation files (train/dev/test_gt) into raw_dir. Returns {split: path}."""
    from huggingface_hub import hf_hub_download  # lazy import: the selftest needs no network

    os.makedirs(raw_dir, exist_ok=True)
    paths: Dict[str, str] = {}
    for split, fname in SPLIT_FILES.items():
        local = os.path.join(raw_dir, fname)
        if not os.path.exists(local):
            print(f"  [download] {fname}")
            hf_hub_download(repo_id, fname, repo_type="dataset", token=_hf_token(), local_dir=raw_dir)
        else:
            print(f"  [exists] {fname}")
        paths[split] = local
    return paths


def repo_revision(repo_id: str = REPO_ID) -> Optional[str]:
    """Current commit of the HF repo (written into the report for reproducibility). None if it cannot be obtained."""
    try:
        from huggingface_hub import HfApi
        return HfApi(token=_hf_token()).dataset_info(repo_id).sha
    except Exception as exc:  # do not block the whole pipeline just because auxiliary information is missing
        print(f"  [warning] could not get the revision: {exc}")
        return None


# --------------------------------------------------------------------------- #
# Step 2 — flatten + check
# --------------------------------------------------------------------------- #
def build_split(raw_path: str, split: str) -> List[Dict[str, Any]]:
    """Flatten 1 split; question_id becomes '<split>_<id>' to avoid collisions across splits."""
    with open(raw_path, encoding="utf-8") as fp:
        coco = json.load(fp)
    n_ann = len(coco.get("annotations") or [])
    flat = flatten_coco_style(coco)
    if len(flat) != n_ann:
        raise ValueError(f"[{split}] {n_ann - len(flat)} annotations point to a non-existent image_id")
    for rec in flat:
        rec["question_id"] = f"{split}_{rec['question_id']}"
        rec["answers"] = [a.strip() for a in rec["answers"] if isinstance(a, str) and a.strip()]
    return flat


def validate_split(flat: List[Dict[str, Any]], split: str,
                   expected: Optional[int] = None) -> Dict[str, Any]:
    """Check 1 split; serious errors -> raise. Returns statistics."""
    if expected is not None and len(flat) != expected:
        raise ValueError(f"[{split}] has {len(flat)} questions, expected {expected}")
    ids = [r["question_id"] for r in flat]
    if len(set(ids)) != len(ids):
        raise ValueError(f"[{split}] duplicate question_id")
    empty = [r["question_id"] for r in flat if not r["answers"]]
    if empty:
        raise ValueError(f"[{split}] {len(empty)} questions without an answer, e.g. {empty[:3]}")
    placeholder = [r["question_id"] for r in flat
                   if any(a.lower() == PLACEHOLDER_ANSWER for a in r["answers"])]
    if placeholder:
        raise ValueError(f"[{split}] {len(placeholder)} questions with the placeholder answer '{PLACEHOLDER_ANSWER}' "
                         f"-> using the Kaggle sample-submission file by mistake?")
    dup_pairs = len(flat) - len({(r["image"], r["question"].strip()) for r in flat})
    return {
        "num_questions": len(flat),
        "num_images": len({r["image"] for r in flat}),
        "duplicate_image_question_pairs": dup_pairs,
        "answers_per_question_max": max(len(r["answers"]) for r in flat),
    }


def make_subset(flat: List[Dict[str, Any]], n: int, seed: int) -> List[str]:
    """Pick n random question_ids, fixed by seed; returns a sorted list."""
    ids = sorted(r["question_id"] for r in flat)
    if n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


# --------------------------------------------------------------------------- #
# Step 3 — images (optional)
# --------------------------------------------------------------------------- #
def ensure_images(zip_dir: str, images_dir: str, repo_id: str = REPO_ID) -> Dict[str, Any]:
    """
    The image zip is stored in zip_dir (Drive) — downloaded only the first time.
    Unzipped into images_dir (the Colab disk /content) — once per session, with a marker.
    Returns {image_root, num_images_in_zip, ...}.
    """
    zip_path = os.path.join(zip_dir, ZIP_NAME)
    if not os.path.exists(zip_path):
        from huggingface_hub import hf_hub_download
        print(f"  [download] {ZIP_NAME} (~5.6 GB) -> {zip_dir}")
        os.makedirs(zip_dir, exist_ok=True)
        t0 = time.time()
        hf_hub_download(repo_id, ZIP_NAME, repo_type="dataset", token=_hf_token(), local_dir=zip_dir)
        print(f"  [done] zip downloaded in {time.time() - t0:.0f}s")
    else:
        print(f"  [exists] {zip_path}")

    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"{zip_path} is not a valid zip (incomplete download?) -> delete the file and run again")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(IMAGE_EXTS)]

    marker = os.path.join(images_dir, ".extracted_ok")
    if not os.path.exists(marker):
        print(f"  [extract] {len(members)} images -> {images_dir}")
        t0 = time.time()
        os.makedirs(images_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(images_dir)
        with open(marker, "w") as fp:
            fp.write(datetime.now(timezone.utc).isoformat())
        print(f"  [done] extracted in {time.time() - t0:.0f}s")
    else:
        print(f"  [exists] images already extracted in {images_dir}")

    return {"zip_path": zip_path, "num_images_in_zip": len(members),
            "image_root": find_image_root(images_dir)}


def check_images(splits: Dict[str, List[Dict[str, Any]]], image_root: str) -> Dict[str, int]:
    """Count images that are referenced but do not exist in image_root."""
    present = set(os.listdir(image_root))
    return {s: sum(1 for r in recs if r["image"] not in present) for s, recs in splits.items()}


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def prepare(out_dir: str, zip_dir: Optional[str] = None, images_dir: str = "/content/vitextvqa_images",
            skip_images: bool = False, subset_n: int = 2000, seed: int = 42,
            repo_id: str = REPO_ID, expected_counts: Optional[Dict[str, int]] = EXPECTED_COUNTS,
            raw_paths: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Run the whole pipeline, write the files to out_dir, return the report (dict)."""
    t_start = time.time()
    zip_dir = zip_dir or out_dir
    print(f"[1] Annotations -> {out_dir}/_raw")
    downloaded = raw_paths is None          # False when the selftest passes a fake file
    if downloaded:
        raw_paths = download_annotations(os.path.join(out_dir, "_raw"), repo_id)

    print("[2] Flatten + check")
    splits: Dict[str, List[Dict[str, Any]]] = {}
    stats: Dict[str, Any] = {}
    for split, path in raw_paths.items():
        flat = build_split(path, split)
        stats[split] = validate_split(flat, split, (expected_counts or {}).get(split))
        _write_json(os.path.join(out_dir, f"{split}.json"), flat)
        splits[split] = flat
        print(f"  {split:5s}: {stats[split]}")

    print(f"[3] Test subset: n={subset_n}, seed={seed}")
    subset_ids = make_subset(splits["test"], subset_n, seed)
    subset_name = f"test_subset{len(subset_ids)}_seed{seed}"
    keep = set(subset_ids)
    _write_json(os.path.join(out_dir, f"{subset_name}_ids.json"), subset_ids, indent=0)
    _write_json(os.path.join(out_dir, f"{subset_name}.json"),
                [r for r in splits["test"] if r["question_id"] in keep])
    print(f"  -> {subset_name}_ids.json + {subset_name}.json")

    images_info: Dict[str, Any] = {"skipped": True}
    if not skip_images:
        print("[4] Images")
        images_info = ensure_images(zip_dir, images_dir, repo_id)
        missing = check_images(splits, images_info["image_root"])
        images_info["missing_per_split"] = missing
        print(f"  missing images per split: {missing}")
        if any(missing.values()):
            raise ValueError(f"Some referenced images do not exist: {missing}")

    report = {
        "dataset": "vitextvqa_official",
        "source_repo": repo_id,
        "source_revision": repo_revision(repo_id) if downloaded else None,
        "licence": "CC BY-NC 3.0",
        "raw_files": {s: {"file": os.path.basename(p), "sha256": _sha256(p)} for s, p in raw_paths.items()},
        "split_stats": stats,
        "subset": {"name": subset_name, "n": len(subset_ids), "seed": seed, "from_split": "test"},
        "images": {k: v for k, v in images_info.items() if k != "zip_path"},
        "elapsed_seconds": round(time.time() - t_start, 1),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(os.path.join(out_dir, "prep_report.json"), report, indent=2)
    print(f"[xong] prep_report.json -> {out_dir}")
    return report


# --------------------------------------------------------------------------- #
# Offline tests
# --------------------------------------------------------------------------- #
def _selftest() -> None:
    """Test the logic with synthetic data, no network needed."""
    import tempfile

    # (a) the W4 function still runs as before
    demo = {"images": [{"id": 7, "filename": "foo.jpg"}],
            "annotations": [{"id": 29, "image_id": 7, "question": "chữ gì?", "answers": ["cool air"]},
                            {"id": 99, "image_id": 999, "question": "mồ côi", "answers": ["x"]}]}
    assert len(flatten_coco_style(demo)) == 1

    with tempfile.TemporaryDirectory() as td:
        def coco(n_img, n_q, answer="đáp án"):
            return {"images": [{"id": i, "filename": f"{i}.jpg"} for i in range(n_img)],
                    "annotations": [{"id": q, "image_id": q % n_img, "question": f"câu {q} ?",
                                     "answers": [answer]} for q in range(n_q)]}
        raw = {}
        for split, (ni, nq) in {"train": (6, 20), "dev": (3, 8), "test": (4, 12)}.items():
            p = os.path.join(td, f"{split}.json")
            _write_json(p, coco(ni, nq))
            raw[split] = p

        # (b) run the full pipeline (images skipped), subset 5
        out = os.path.join(td, "out")
        rep = prepare(out, skip_images=True, subset_n=5, seed=42,
                      expected_counts={"train": 20, "dev": 8, "test": 12}, raw_paths=raw)
        assert rep["split_stats"]["test"]["num_questions"] == 12
        ids = json.load(open(os.path.join(out, "test_subset5_seed42_ids.json"), encoding="utf-8"))
        assert len(ids) == 5 and all(i.startswith("test_") for i in ids)
        assert ids == make_subset(json.load(open(os.path.join(out, "test.json"), encoding="utf-8")), 5, 42)

        # (c) must BLOCK the Kaggle sample file ('your answer')
        bad = os.path.join(td, "bad.json")
        _write_json(bad, coco(4, 12, answer="your answer"))
        try:
            validate_split(build_split(bad, "test"), "test")
            raise AssertionError("'your answer' not blocked")
        except ValueError as exc:
            assert "your answer" in str(exc)

        # (d) a wrong question count must be blocked
        try:
            validate_split(build_split(raw["test"], "test"), "test", expected=999)
            raise AssertionError("wrong question count not blocked")
        except ValueError:
            pass

        # (e) unzip + check images from a fake zip (with a nested folder level)
        zdir = os.path.join(td, "zip")
        os.makedirs(zdir)
        with zipfile.ZipFile(os.path.join(zdir, ZIP_NAME), "w") as zf:
            for i in range(6):
                zf.writestr(f"images/{i}.jpg", b"x")
        info = ensure_images(zdir, os.path.join(td, "img"))
        assert info["num_images_in_zip"] == 6 and info["image_root"].endswith("images")
        splits = {s: build_split(p, s) for s, p in raw.items()}
        assert check_images(splits, info["image_root"]) == {"train": 0, "dev": 0, "test": 0}
        info2 = ensure_images(zdir, os.path.join(td, "img"))   # 2nd time: not unzipped again
        assert info2["image_root"] == info["image_root"]
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare the official ViTextVQA (minhquan6203/ViTextVQA).")
    ap.add_argument("--out_dir", help="Output folder (Drive), e.g. .../data/vitextvqa_official")
    ap.add_argument("--zip_dir", default=None, help="Where to store the image zip (default = out_dir)")
    ap.add_argument("--images_dir", default="/content/vitextvqa_images", help="Where to extract the images (Colab disk)")
    ap.add_argument("--skip_images", action="store_true", help="Annotations only, do not download/extract images")
    ap.add_argument("--subset_n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repo_id", default=REPO_ID)
    ap.add_argument("--selftest", action="store_true", help="Run the offline tests, then exit")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
        return
    if not args.out_dir:
        ap.error("--out_dir is required (unless --selftest)")
    prepare(args.out_dir, zip_dir=args.zip_dir, images_dir=args.images_dir,
            skip_images=args.skip_images, subset_n=args.subset_n, seed=args.seed, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
