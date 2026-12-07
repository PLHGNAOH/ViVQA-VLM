# src/data — data preparation, OCR, audits

| File | Purpose |
|---|---|
| `prepare_vivqa.py`, `prepare_vitextvqa.py` | Download + prepare ViVQA and the official ViTextVQA (fixed splits, sha256 recorded) |
| `vivqa_dataset.py` | Normalises both datasets into one canonical sample schema |
| `make_train_subset.py` | Fixed train subsets selected by image (seed 42) |
| `check_split_overlap.py` | Train/dev → test leakage check |
| `ocr.py` | PaddleOCR / VietOCR engines + resumable OCR cache (v2) |
| `exif_audit.py` | Checks whether the EXIF rotation flag corrupts the OCR cache (W14) |
| `make_audit_sheet.py` | Manual review sheet (data audit + error audit, W07) |
| `analyze_dataset.py` | Week-2 dataset statistics (question types: yes/no · counting · object · text · reasoning) |

Inputs and outputs live under `data/` on Drive (`data/<dataset>/…`, `data/<dataset>/ocr/`); every split records its seed.
