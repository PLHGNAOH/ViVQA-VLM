"""
prepare_vivqa.py — Prepares the ViVQA dataset (Tran et al., PACLIC 2021).

The REAL ViVQA (NOT ViVQA-X): the official source github.com/kh4nh12/ViVQA ships 2
CSV files (train.csv + test.csv) with the columns: [Unnamed: 0, question, answer, img_id, type].
Images are NOT included in the CSV — ``img_id`` is an MS COCO 2014 image id and must be downloaded separately from
the host images.cocodataset.org.

This script (only common libraries + requests/pandas/tqdm):
    1) Downloads train.csv/test.csv (if not already in out_dir/_csv/).
    2) Reads them with pandas, drops the "Unnamed: 0" column, decodes the ``type`` column (COCO-QA convention).
    3) NFC-normalises the Vietnamese question/answer.
    4) Builds records in the unified schema (answers is ALWAYS a list).
    5) Cuts VAL from train.csv by val_ratio (seeded shuffle); test.csv is kept as TEST.
    6) Downloads the required COCO images (multi-threaded, resumable, with a host smoke test first).
    7) Fills record["image"], drops records with broken images, writes {train,val,test}.json.
    8) Writes prep_report.json (statistics + run time).

RUN:
    python -m src.data.prepare_vivqa --out_dir data/vivqa
    python -m src.data.prepare_vivqa --out_dir data/vivqa_smoke --limit 20   # smoke test

NOTE: the script DOES download data over the network when run. Running it is up to the user.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from tqdm import tqdm


# =============================================================================
# Source configuration constants
# =============================================================================
CSV_URLS: Dict[str, str] = {
    "train": "https://raw.githubusercontent.com/kh4nh12/ViVQA/main/train.csv",
    "test": "https://raw.githubusercontent.com/kh4nh12/ViVQA/main/test.csv",
}

# COCO-QA question-type label convention (inherited by ViVQA).
TYPE_MAP: Dict[int, str] = {
    0: "object",
    1: "number",
    2: "color",
    3: "location",
}

# The two possible image splits on the COCO 2014 host.
COCO_HOST = "http://images.cocodataset.org"
COCO_SPLITS = ("train2014", "val2014")

# Timeout (seconds) for each image/CSV request.
REQ_TIMEOUT = 30


# =============================================================================
# 1) TEXT NORMALISATION
# =============================================================================
def nfc(text: Any) -> str:
    """Normalise a string to Unicode NFC form (mandatory for Vietnamese)."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return unicodedata.normalize("NFC", text).strip()


def decode_type(raw: Any) -> str:
    """Decode the ``type`` column (COCO-QA int) → text label; unknown code → 'unknown'."""
    try:
        return TYPE_MAP.get(int(raw), "unknown")
    except (TypeError, ValueError):
        return "unknown"


# =============================================================================
# 2) DOWNLOAD CSV
# =============================================================================
def download_csv(url: str, dest_path: str) -> None:
    """Download 1 CSV file to ``dest_path`` if it does not exist yet (simple resumable)."""
    if os.path.exists(dest_path):
        print(f"  [cached] {os.path.basename(dest_path)} already present, skipping download.")
        return
    print(f"  [get] {url}")
    resp = requests.get(url, timeout=REQ_TIMEOUT)
    resp.raise_for_status()
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "wb") as fh:
        fh.write(resp.content)
    print(f"  [ok] saved {dest_path} ({len(resp.content)} bytes)")


def load_csv(csv_path: str) -> pd.DataFrame:
    """Read a CSV with pandas, dropping the 'Unnamed: 0' column if present."""
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in df.columns if str(c).startswith("Unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df


# =============================================================================
# 3) BUILD RECORDS FROM THE DATAFRAME
# =============================================================================
def build_records(df: pd.DataFrame, origin: str) -> List[Dict[str, Any]]:
    """
    Convert each CSV row → an intermediate record (no question_id/image yet).

    ``origin`` ∈ {"train", "test"} — used to decide the order in which COCO image splits are tried.
    answers is ALWAYS a list; img_id is cast to int.
    """
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        try:
            img_id = int(row["img_id"])
        except (TypeError, ValueError, KeyError):
            # Drop rows without a valid img_id (cannot be mapped to a COCO image).
            continue
        records.append({
            "question": nfc(row.get("question")),
            "answers": [nfc(row.get("answer"))],
            "img_id": img_id,
            "question_type": decode_type(row.get("type")),
            "image": None,          # filled in after the images are downloaded
            "_origin": origin,      # internal: CSV source used to choose the order of image splits
        })
    return records


def assign_question_ids(records: List[Dict[str, Any]], split: str) -> None:
    """Assign a unique question_id according to the final split: f'{split}_{i}' (in-place)."""
    for i, rec in enumerate(records):
        rec["question_id"] = f"{split}_{i}"


# =============================================================================
# 4) CUT VAL
# =============================================================================
def split_train_val(
    train_records: List[Dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Shuffle train_records (fixed seed) and split off val_ratio as VAL.

    Returns (remaining_train, val). VAL is taken from the START of the shuffled list.
    """
    rng = random.Random(seed)
    shuffled = train_records[:]
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_ratio))
    val = shuffled[:n_val]
    train = shuffled[n_val:]
    return train, val


# =============================================================================
# 5) DOWNLOAD COCO IMAGES
# =============================================================================
def coco_filename(split: str, img_id: int) -> str:
    """Standard COCO file name: COCO_<split>_<12-digit img_id>.jpg."""
    return f"COCO_{split}_{img_id:012d}.jpg"


def coco_url(split: str, img_id: int) -> str:
    """COCO image URL corresponding to split + img_id."""
    return f"{COCO_HOST}/{split}/{coco_filename(split, img_id)}"


def trial_order(origin: str) -> Tuple[str, ...]:
    """
    Order in which image splits are tried, by CSV source.

    Images from train.csv: try 'train2014' first; images from test.csv: try 'val2014' first.
    """
    if origin == "test":
        return ("val2014", "train2014")
    return ("train2014", "val2014")


def download_image(
    img_id: int,
    order: Tuple[str, ...],
    images_dir: str,
    timeout: int = REQ_TIMEOUT,
) -> Dict[str, Any]:
    """
    Download one COCO image following the split order ``order``. Resumable: skipped if already present.

    Returns a dict: {img_id, image (file name|None), split (|None), status}.
    status ∈ {cached, downloaded, not_found, network_error}.
      - not_found: the host responded (e.g. 404) but no split has the image.
      - network_error: could NOT connect to the host on any attempt.
    """
    # (a) already downloaded earlier under any possible split?
    for split in order:
        fname = coco_filename(split, img_id)
        dest = os.path.join(images_dir, fname)
        if os.path.exists(dest):
            return {"img_id": img_id, "image": fname, "split": split, "status": "cached"}

    # (b) try loading in order.
    got_response = False
    for split in order:
        fname = coco_filename(split, img_id)
        dest = os.path.join(images_dir, fname)
        url = coco_url(split, img_id)
        try:
            resp = requests.get(url, stream=True, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            continue  # network error on this split → try the next split
        got_response = True
        if resp.status_code == 200:
            tmp = dest + ".part"
            os.makedirs(os.path.dirname(tmp), exist_ok=True)  # make sure the image folder exists
            try:
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            fh.write(chunk)
                os.replace(tmp, dest)  # atomic: the file only appears once the download is complete
            finally:
                resp.close()
                if os.path.exists(tmp):
                    os.remove(tmp)
            return {"img_id": img_id, "image": fname, "split": split, "status": "downloaded"}
        resp.close()

    status = "not_found" if got_response else "network_error"
    return {"img_id": img_id, "image": None, "split": None, "status": status}


def smoke_test_host(sample_img_id: int, order: Tuple[str, ...], images_dir: str) -> None:
    """
    Try downloading exactly 1 image to make sure the COCO host is reachable, BEFORE the bulk download.

    On network_error → print a clear error and exit (avoids 10k useless retries).
    (not_found still counts as host OK — that image just happens to be missing.)
    """
    print(f"[smoke] trying to download 1 image (img_id={sample_img_id}) to check the COCO host...")
    result = download_image(sample_img_id, order, images_dir)
    if result["status"] == "network_error":
        print(
            "[ERROR] Cannot connect to the COCO image host "
            f"({COCO_HOST}). Check the network/proxy and run again. Stopped.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[smoke] OK — host responded (status={result['status']}).")


def collect_unique_images(all_records: List[Dict[str, Any]]) -> Dict[int, Tuple[str, ...]]:
    """
    Collect the UNIQUE img_ids of all 3 splits → order in which image splits are tried.

    If an img_id appears in both train and test, the train order takes priority.
    """
    order_by_id: Dict[int, Tuple[str, ...]] = {}
    for rec in all_records:
        img_id = rec["img_id"]
        origin = rec["_origin"]
        if img_id not in order_by_id:
            order_by_id[img_id] = trial_order(origin)
        elif origin == "train":
            # train takes priority (overrides the test order if present).
            order_by_id[img_id] = trial_order("train")
    return order_by_id


def download_all_images(
    order_by_id: Dict[int, Tuple[str, ...]],
    images_dir: str,
    workers: int,
) -> Tuple[Dict[int, str], List[int]]:
    """
    Multi-threaded download of all required images, with tqdm.

    Returns (id2file: img_id→downloaded file name, failed: list of failed img_ids).
    """
    os.makedirs(images_dir, exist_ok=True)
    id2file: Dict[int, str] = {}
    failed: List[int] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_image, img_id, order, images_dir): img_id
            for img_id, order in order_by_id.items()
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="images", unit="img"):
            res = fut.result()
            if res["image"] is not None:
                id2file[res["img_id"]] = res["image"]
            else:
                failed.append(res["img_id"])
    return id2file, failed


# =============================================================================
# 6) FILL IN IMAGES + WRITE FILES
# =============================================================================
def attach_images(
    records: List[Dict[str, Any]],
    id2file: Dict[int, str],
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Fill record['image'] from id2file; drop records whose image download failed.

    Returns (kept_records, number_dropped). Also removes the internal key '_origin'.
    """
    kept: List[Dict[str, Any]] = []
    dropped = 0
    for rec in records:
        fname = id2file.get(rec["img_id"])
        if fname is None:
            dropped += 1
            continue
        rec["image"] = fname
        rec.pop("_origin", None)
        kept.append(rec)
    return kept, dropped


def write_json(records: List[Dict[str, Any]], path: str) -> None:
    """Write a list of records to JSON (ensure_ascii=False to keep Vietnamese text)."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)


# =============================================================================
# 7) MAIN
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out_dir", default="data/vivqa",
                        help="Output folder (default: data/vivqa).")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Fraction of train.csv split off as VAL (default: 0.1).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Shuffle seed when splitting off VAL (default: 42).")
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of image download threads (default: 16).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit the number of rows read per CSV for a smoke test (default: None = all).")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = args.out_dir
    csv_dir = os.path.join(out_dir, "_csv")
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)
    # Create the image folder BEFORE both the smoke test and the bulk download loop,
    # avoid FileNotFoundError when writing the .part file.
    os.makedirs(images_dir, exist_ok=True)

    print("=" * 78)
    print(f"ViVQA prepare | out_dir={out_dir} | seed={args.seed} | "
          f"val_ratio={args.val_ratio} | workers={args.workers} | limit={args.limit}")
    print("=" * 78)

    # --- (1) download CSV -------------------------------------------------
    print("[1] Downloading source CSVs...")
    csv_paths: Dict[str, str] = {}
    for name, url in CSV_URLS.items():
        dest = os.path.join(csv_dir, f"{name}.csv")
        download_csv(url, dest)
        csv_paths[name] = dest

    # --- (2) read + decode type --------------------------------------------
    print("[2] Reading CSVs with pandas + decoding the 'type' column...")
    df_train = load_csv(csv_paths["train"])
    df_test = load_csv(csv_paths["test"])
    if args.limit is not None:
        # Take a RANDOM SAMPLE by seed (instead of the first N rows) so the distribution
        # question_type covers all types in the smoke test.
        df_train = df_train.sample(
            n=min(args.limit, len(df_train)), random_state=args.seed
        ).reset_index(drop=True)
        df_test = df_test.sample(
            n=min(args.limit, len(df_test)), random_state=args.seed
        ).reset_index(drop=True)
    print(f"  train.csv: {len(df_train)} rows, columns={list(df_train.columns)}")
    print(f"  test.csv : {len(df_test)} rows, columns={list(df_test.columns)}")

    # Print the question_type distribution for the user to check.
    for name, df in (("train", df_train), ("test", df_test)):
        if "type" in df.columns:
            decoded = df["type"].map(decode_type)
            print(f"  [{name}] question_type distribution:")
            print(decoded.value_counts().to_string())
        else:
            print(f"  [{name}] WARNING: column 'type' not found.")

    # --- (3)+(4) build records (already NFC) -------------------------------
    print("[3/4] Sinh record (NFC + schema)...")
    train_all = build_records(df_train, origin="train")
    test_records = build_records(df_test, origin="test")

    # --- (5) cut VAL from train --------------------------------------------
    print("[5] Splitting VAL off train...")
    train_records, val_records = split_train_val(train_all, args.val_ratio, args.seed)
    assign_question_ids(train_records, "train")
    assign_question_ids(val_records, "val")
    assign_question_ids(test_records, "test")
    print(f"  train={len(train_records)} | val={len(val_records)} | test={len(test_records)}")

    # --- (6) download COCO images ------------------------------------------
    print("[6] Preparing the COCO image download...")
    all_records = train_records + val_records + test_records
    order_by_id = collect_unique_images(all_records)
    n_unique = len(order_by_id)
    print(f"  UNIQUE images to download: {n_unique}")

    if n_unique == 0:
        print("[ERROR] No valid img_id at all — stopping.", file=sys.stderr)
        return 1

    # smoke-test the host before the bulk download.
    first_id = next(iter(order_by_id))
    smoke_test_host(first_id, order_by_id[first_id], images_dir)

    id2file, failed = download_all_images(order_by_id, images_dir, args.workers)
    print(f"  Downloaded: {len(id2file)} | failed: {len(failed)}")

    # log the failed img_id.
    failed_path = os.path.join(out_dir, "failed_images.txt")
    with open(failed_path, "w", encoding="utf-8") as fh:
        for img_id in failed:
            fh.write(f"{img_id}\n")
    if failed:
        print(f"  Broken-image log -> {failed_path}")

    # --- (7) fill in images + write JSON -----------------------------------
    print("[7] Filling record['image'] + writing JSON...")
    split_counts: Dict[str, int] = {}
    dropped_total = 0
    for split_name, recs in (("train", train_records),
                             ("val", val_records),
                             ("test", test_records)):
        kept, dropped = attach_images(recs, id2file)
        dropped_total += dropped
        write_json(kept, os.path.join(out_dir, f"{split_name}.json"))
        split_counts[split_name] = len(kept)
        print(f"  {split_name}: kept {len(kept)} | dropped (broken images) {dropped}")

    # --- (8) prep_report.json ----------------------------------------------
    elapsed = round(time.time() - t0, 2)
    report = {
        "dataset": "vivqa",
        "source": "github.com/kh4nh12/ViVQA (train.csv + test.csv)",
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "limit": args.limit,
        "split_record_counts": split_counts,
        "records_dropped_missing_image": dropped_total,
        "images_needed_unique": n_unique,
        "images_downloaded": len(id2file),
        "images_failed": len(failed),
        "elapsed_seconds": elapsed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path = os.path.join(out_dir, "prep_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print("=" * 78)
    print("REPORT:", json.dumps(report, ensure_ascii=False, indent=2))
    print(f"-> {report_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
