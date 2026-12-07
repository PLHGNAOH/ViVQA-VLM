"""
ocr.py — Extracts & CACHES the text in images (OCR) for OCR-enhanced prompting (W08).

WHY SEPARATE & CACHED:
    - The proposal requires the ablation "with / without OCR-enhanced prompting". OCR is slow and its output
      may change with library versions -> OCR EVERY image ONCE, save it to JSON, then every run
      (eval and training) only LOOKS UP the cache -> the baseline and the improved runs get the same OCR input.
    - OCR runs in a SEPARATE Colab session (the OCR libraries are not needed in the VLM session).

BACKENDS (PaddleOCR 3.x — `pip install paddleocr` now only ships 3.x, whose API differs from 2.x):
    - "paddleocr"        : PaddleOCR(lang="vi") pipeline = text detection + recognition (Latin model).
    - "paddledet_vietocr": PaddleOCR only DETECTS text boxes (same detection model) + VietOCR RECOGNISES Vietnamese.
    - "mock"             : fake engine for offline tests (nothing to install).

CACHE FORMAT (v2) — one file per backend, e.g. <drive>/data/vitextvqa_official/ocr/paddleocr.json:
    {"format": "vivqa-vlm/ocr-cache/v2", "backend": ..., "engine_info": {versions, model names, device},
     "images": {"<image_name>": {"w":..,"h":..,"lines":[{"text","conf","box":[x0,y0,x1,y1]}]}},
     "timing": {"images": n, "sec": total}}
    conf + box are stored too -> filtering by confidence / "wrong region" analysis later needs NO new OCR.
    Cache key = IMAGE FILE NAME (ViTextVQA: 16,762 images, names are unique across splits).

Run (Colab, separate OCR session):
    python -m src.data.ocr --dataset vitextvqa_official --backend paddleocr --device gpu \
        --files dev_subset300_seed42.json --limit_images 100        # measure speed first
Offline test:
    python -m src.data.ocr --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

CACHE_FORMAT = "vivqa-vlm/ocr-cache/v2"
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/ViVQA-VLM"
DATASET_DIRS = {"vivqa": "data/vivqa", "vitextvqa_official": "data/vitextvqa_official"}
OCR_SUBDIR = "ocr"
# Prompt defaults (re-selected on dev in W08 step 5; the values actually used are written to run_signature)
OCR_DEFAULTS = {"template": "v1", "max_chars": 600, "min_conf": 0.0}
MAX_ERROR_FRAC = 0.01        # > 1% of images with OCR errors -> stop (same threshold as dropping samples in training)
FAIL_FAST_N = 20             # W11: the FIRST N images of a run all fail -> installation error -> stop, do NOT store failed images


def default_cache_path(drive_root: str, dataset: str, backend: str) -> str:
    return os.path.join(drive_root, DATASET_DIRS[dataset], OCR_SUBDIR, f"{backend}.json")


# =============================================================================
# 1) PURE FUNCTIONS (testable without the OCR libraries)
# =============================================================================
def poly_to_box(poly: Any) -> List[int]:
    """4-point polygon (list or numpy) -> axis-aligned box [x0, y0, x1, y1] (integers)."""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [int(min(xs)), int(min(ys)), int(round(max(xs))), int(round(max(ys)))]


def sort_reading_order(boxes: List[List[int]]) -> List[int]:
    """
    Reading order (top -> bottom, left -> right) for text boxes: boxes whose vertical centres are close
    (difference < half the median height) are grouped into one line, then each line is sorted by x.
    Returns the list of INDICES in reading order.
    """
    if not boxes:
        return []
    heights = sorted(max(1, b[3] - b[1]) for b in boxes)
    tol = heights[len(heights) // 2] / 2.0
    order = sorted(range(len(boxes)), key=lambda i: ((boxes[i][1] + boxes[i][3]) / 2.0, boxes[i][0]))
    rows: List[List[int]] = []
    row_y: List[float] = []
    for i in order:
        yc = (boxes[i][1] + boxes[i][3]) / 2.0
        if rows and abs(yc - row_y[-1]) <= tol:
            rows[-1].append(i)
            row_y[-1] = sum((boxes[j][1] + boxes[j][3]) / 2.0 for j in rows[-1]) / len(rows[-1])
        else:
            rows.append([i])
            row_y.append(yc)
    return [i for row in rows for i in sorted(row, key=lambda j: boxes[j][0])]


def lines_from_paddle3(res: Any) -> List[Dict[str, Any]]:
    """
    The result for one image from PaddleOCR 3.x (OCRResult, accessed like a dict):
        rec_texts (list str), rec_scores (list float), rec_polys (list of polygons) — already in reading order.
    """
    texts = list(res["rec_texts"]) if res is not None else []
    scores = list(res["rec_scores"]) if texts else []
    polys = list(res["rec_polys"]) if texts else []
    if not (len(texts) == len(scores) == len(polys)):
        raise ValueError(f"PaddleOCR returned mismatched element counts: {len(texts)}/{len(scores)}/{len(polys)}")
    out = []
    for t, c, p in zip(texts, scores, polys):
        t = str(t).strip()
        if t:
            out.append({"text": t, "conf": round(float(c), 4), "box": poly_to_box(p)})
    return out


def lines_to_texts(entry: Dict[str, Any], max_chars: Optional[int], min_conf: float = 0.0) -> Tuple[List[str], bool]:
    """
    The OCR lines of one image -> list of strings for the prompt.
    Filter conf < min_conf (conf None = keep), keep the reading order, TRUNCATE when the joined length (" | ") exceeds max_chars.
    Returns (texts, was_truncated).
    """
    from src.prompting.builder import OCR_JOINER
    kept = [ln["text"].strip() for ln in entry.get("lines", [])
            if ln.get("text", "").strip() and (ln.get("conf") is None or float(ln["conf"]) >= min_conf)]
    if not max_chars:
        return kept, False
    out: List[str] = []
    used = 0
    for t in kept:
        add = len(t) + (len(OCR_JOINER) if out else 0)
        if used + add > max_chars:
            if not out:                      # a single line is already too long -> truncate that line
                out.append(t[:max_chars])
            return out, True
        out.append(t)
        used += add
    return out, False


# =============================================================================
# 2) CACHE: read / safe write / summary
# =============================================================================
def _normalize_entry(v: Any) -> Dict[str, Any]:
    """Accept the old format (list of strings) -> {lines:[{text, conf=None}]}."""
    if isinstance(v, list):
        return {"lines": [{"text": str(t), "conf": None} for t in v if str(t).strip()]}
    return v


def load_ocr_cache(cache_path: str) -> Dict[str, Any]:
    """Read the cache (v2 or the old {image: [strings]}); no file -> empty cache."""
    if not cache_path or not os.path.exists(cache_path):
        return {"format": CACHE_FORMAT, "backend": None, "engine_info": {}, "images": {}, "timing": {}}
    with open(cache_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if raw.get("format") == CACHE_FORMAT:
        raw.setdefault("timing", {})
        return raw
    return {"format": "legacy-v1", "backend": None, "engine_info": {},
            "images": {k: _normalize_entry(v) for k, v in raw.items()}, "timing": {}}


def save_ocr_cache(cache: Dict[str, Any], cache_path: str) -> None:
    """Write .tmp then rename -> a Colab disconnect in the middle of a write cannot corrupt the cache."""
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cache, f, ensure_ascii=False, indent=0)
    os.replace(tmp, cache_path)


def cache_fingerprint(cache: Dict[str, Any], keys: Iterable[str]) -> str:
    """sha256 of exactly the cache part a run uses (the images in keys) -> a growing cache does not change old run signatures."""
    imgs = cache["images"]
    part = {k: imgs[k].get("lines", []) for k in sorted(set(keys))}
    return hashlib.sha256(json.dumps(part, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# =============================================================================
# 3) ATTACH OCR TO SAMPLES (shared by run_baseline and train_qlora)
# =============================================================================
def attach_ocr(samples: List[Dict[str, Any]], cache: Dict[str, Any], max_chars: Optional[int],
               min_conf: float = 0.0) -> Dict[str, Any]:
    """
    Attach s["ocr_texts"] to each sample. Image missing from the cache -> RAISE AN ERROR (never silently
    run as zero-shot). Failed OCR images > 1% -> error. Returns statistics for the log.
    """
    imgs = cache["images"]
    keys = [os.path.basename(s["image_path"]) for s in samples]
    missing = sorted({k for k in keys if k not in imgs})
    if missing:
        raise KeyError(f"{len(missing)} images are not in the OCR cache yet, e.g. {missing[:3]} -> run OCR on these files first")
    uniq = sorted(set(keys))
    n_err = sum(1 for k in uniq if imgs[k].get("error"))
    if uniq and n_err / len(uniq) > MAX_ERROR_FRAC:
        raise ValueError(f"{n_err}/{len(uniq)} images failed OCR (> {MAX_ERROR_FRAC:.0%}) -> check the cache")
    with_text, truncated, chars = 0, 0, []
    for s, k in zip(samples, keys):
        texts, cut = lines_to_texts(imgs[k], max_chars, min_conf)
        s["ocr_texts"] = texts
        with_text += bool(texts)
        truncated += cut
        chars.append(sum(len(t) for t in texts))
    n = max(len(samples), 1)
    return {"n_samples": len(samples), "n_images": len(uniq), "n_ocr_errors": n_err,
            "pct_samples_with_text": round(100 * with_text / n, 2),
            "pct_samples_truncated": round(100 * truncated / n, 2),
            "mean_chars": round(sum(chars) / n, 1),
            "subset_sha256": cache_fingerprint(cache, keys)}


def setup_ocr_prompting(cfg: Dict[str, Any], samples: List[Dict[str, Any]], cache_path: str,
                        template: str = OCR_DEFAULTS["template"], max_chars: Optional[int] = OCR_DEFAULTS["max_chars"],
                        min_conf: float = OCR_DEFAULTS["min_conf"]) -> Dict[str, Any]:
    """
    Load the cache + attach OCR to samples + write the OCR settings to cfg["prompting"]["ocr"].
    Because they live in cfg["prompting"], everything that affects the prompt (backend, OCR model, cache part used,
    template, threshold) automatically enters run_signature -> changing anything makes it a different run.
    """
    from src.prompting.builder import OCR_TEMPLATES
    if template not in OCR_TEMPLATES:
        raise ValueError(f"--ocr_template must be one of {sorted(OCR_TEMPLATES)}")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"OCR cache {cache_path} not found -> run `python -m src.data.ocr` first")
    cache = load_ocr_cache(cache_path)
    stats = attach_ocr(samples, cache, max_chars, min_conf)
    info = cache.get("engine_info") or {}
    cfg["prompting"]["ocr"] = {
        "backend": cache.get("backend"), "cache_format": cache.get("format"),
        "engine": {k: info.get(k) for k in ("paddleocr", "det_model", "rec_model", "lang", "vietocr_config")},
        "cache_file": os.path.basename(cache_path), "subset_sha256": stats["subset_sha256"],
        "template": template, "max_chars": max_chars, "min_conf": min_conf,
    }
    return stats


# =============================================================================
# 4) OCR ENGINE (lazy import: this module still imports on machines without paddle)
# =============================================================================
class BaseOCREngine:
    backend = "base"
    info: Dict[str, Any] = {}

    def read(self, image_path: str) -> Dict[str, Any]:
        """Returns {"w", "h", "lines": [{"text", "conf", "box"}]} in reading order."""
        raise NotImplementedError


class MockOCREngine(BaseOCREngine):
    """Fake engine: fixed text keyed by file name -> offline test of the cache/resume loop."""
    backend = "mock"

    def __init__(self, **_kw):
        self.info = {"engine": "mock"}

    def read(self, image_path: str) -> Dict[str, Any]:
        name = os.path.basename(image_path)
        return {"w": 100, "h": 50, "lines": [{"text": f"MOCK {name}", "conf": 0.9, "box": [0, 0, 50, 10]},
                                             {"text": "dòng hai", "conf": 0.3, "box": [0, 20, 50, 30]}]}


def _require_paddleocr3():
    import paddleocr
    major = int(str(paddleocr.__version__).split(".")[0])
    if major < 3:
        raise RuntimeError(f"paddleocr >= 3 is required (found {paddleocr.__version__}) -> pip install -U paddleocr")
    return paddleocr


def _paddle_version() -> Optional[str]:
    try:
        import paddle
        return paddle.__version__
    except Exception:
        return None


def _make_text_detection(po: Any, det_model: str, device: str) -> Any:
    """
    Text detection model. W11: on CPU, Paddle 3.3 + oneDNN (MKL-DNN) fails on every image
    ("ConvertPirAttribute2RuntimeAttribute not support", notebook 19 first attempt) -> on CPU oneDNN is DISABLED.
    GPU: keep the old call (same configuration as the W08–W10 ViTextVQA cache).
    """
    if device.startswith("gpu"):
        return po.TextDetection(model_name=det_model, device=device)
    try:
        return po.TextDetection(model_name=det_model, device=device, enable_mkldnn=False)
    except TypeError as e:
        raise RuntimeError(f"paddleocr {po.__version__} does not accept enable_mkldnn -> cannot run safely on CPU: {e}")


def _image_size(image_path: str) -> Tuple[int, int]:
    from PIL import Image
    with Image.open(image_path) as im:
        return im.size


EXIF_FIX = "transpose-v1 (W14 R-EXIF)"     # written into engine_info of the fixed engine


def exif_orientation_of(image_path: str) -> int:
    """EXIF Orientation flag (1 = normal; missing / invalid -> 1)."""
    from PIL import Image
    with Image.open(image_path) as im:
        try:
            o = int(im.getexif().get(274, 1))
        except Exception:
            return 1
    return o if 2 <= o <= 8 else 1


def oriented_image(image_path: str) -> Tuple[Any, Optional[str]]:
    """
    W14 (rule R-EXIF, L1 confirmed): Paddle reads images with OpenCV, and OpenCV ROTATES by the EXIF flag automatically; PIL does NOT.
    Before W14, images with a rotation flag had their boxes detected on the rotated image but cropped from the unrotated image -> garbage text
    (164/165 images differ from the cache, 0/200 control images).
    Returns (PIL RGB image used for CROPPING, path given to Paddle for DETECTION):
      - image without a rotation flag -> (original image, None): Paddle still reads the original file -> W08–W10 behaviour KEPT;
      - image with a rotation flag    -> (rotated image, temporary PNG without the flag): OpenCV and PIL see the SAME image.
    The caller must delete the temporary PNG (if any).
    """
    import tempfile
    from PIL import Image, ImageOps
    if exif_orientation_of(image_path) == 1:
        return Image.open(image_path).convert("RGB"), None
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    fd, tmp = tempfile.mkstemp(prefix="exif_", suffix=".png")
    os.close(fd)
    img.save(tmp)
    return img, tmp


class PaddleOCREngine(BaseOCREngine):
    """Full PaddleOCR 3.x pipeline, lang='vi' (detection + recognition). Document rotation/unwarping disabled: real scene photos, not scans."""
    backend = "paddleocr"

    def __init__(self, device: str = "gpu", lang: str = "vi"):
        po = _require_paddleocr3()
        self._ocr = po.PaddleOCR(lang=lang, device=device, use_doc_orientation_classify=False,
                                 use_doc_unwarping=False, use_textline_orientation=False)
        params = getattr(self._ocr, "_params", {}) or {}
        self.info = {"engine": "PaddleOCR pipeline", "paddleocr": po.__version__, "paddlepaddle": _paddle_version(),
                     "lang": lang, "device": device,
                     "det_model": params.get("text_detection_model_name"),
                     "rec_model": params.get("text_recognition_model_name"),
                     "textline_orientation": False}

    def read(self, image_path: str) -> Dict[str, Any]:
        w, h = _image_size(image_path)
        res = self._ocr.predict(image_path)
        return {"w": w, "h": h, "lines": lines_from_paddle3(res[0] if res else None)}


class PaddleDetVietOCREngine(BaseOCREngine):
    """
    PaddleOCR 3.x ONLY detects text boxes (same detection model as the "paddleocr" backend -> only the RECOGNITION part differs)
    + VietOCR (vgg_transformer) reads each box. Install VietOCR with `pip install --no-deps vietocr`
    + `pip install gdown einops` (the PyPI release pins pillow==10.2.0 and would downgrade Colab's Pillow).
    """
    backend = "paddledet_vietocr"

    def __init__(self, device: str = "gpu", det_model: Optional[str] = None, lang: str = "vi"):
        po = _require_paddleocr3()
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor
        if det_model is None:                           # take exactly the detection model used by the lang='vi' pipeline
            det_model, _ = po.PaddleOCR._get_ocr_model_names(None, lang, None)
        self._det = _make_text_detection(po, det_model, device)
        vcfg = Cfg.load_config_from_name("vgg_transformer")
        vcfg["device"] = "cuda:0" if device.startswith("gpu") else "cpu"
        vcfg["predictor"]["beamsearch"] = False
        self._rec = Predictor(vcfg)
        self.info = {"engine": "PaddleOCR TextDetection + VietOCR", "paddleocr": po.__version__,
                     "paddlepaddle": _paddle_version(), "lang": lang,
                     "device": device, "det_model": det_model, "rec_model": "vietocr/vgg_transformer",
                     "vietocr_config": "vgg_transformer, beamsearch=False", "exif": EXIF_FIX}
        if not device.startswith("gpu"):                # written only when running on CPU -> the GPU info stays as in W08–W10
            self.info["det_mkldnn"] = False

    def read(self, image_path: str) -> Dict[str, Any]:
        import time as _time
        img, tmp_png = oriented_image(image_path)       # W14: detect and crop on the SAME image (see oriented_image)
        t_det0 = _time.perf_counter()
        try:
            det = self._det.predict(tmp_png or image_path)
        finally:
            if tmp_png:
                os.remove(tmp_png)
        sec_det = _time.perf_counter() - t_det0
        w, h = img.size
        polys = list(det[0]["dt_polys"]) if det else []
        boxes = [poly_to_box(p) for p in polys]
        boxes = [[max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])] for b in boxes]
        boxes = [b for b in boxes if b[2] - b[0] >= 4 and b[3] - b[1] >= 4]
        boxes = [boxes[i] for i in sort_reading_order(boxes)]
        if not boxes:
            return {"w": w, "h": h, "lines": [], "sec_det": sec_det, "sec_rec": 0.0}
        crops = [img.crop(tuple(b)) for b in boxes]
        t_rec0 = _time.perf_counter()
        texts, probs = self._rec.predict_batch(crops, return_prob=True)
        sec_rec = _time.perf_counter() - t_rec0
        lines = [{"text": str(t).strip(), "conf": round(float(p), 4), "box": b}
                 for t, p, b in zip(texts, probs, boxes) if str(t).strip()]
        return {"w": w, "h": h, "lines": lines, "sec_det": sec_det, "sec_rec": sec_rec}


ENGINES = {"mock": MockOCREngine, "paddleocr": PaddleOCREngine, "paddledet_vietocr": PaddleDetVietOCREngine}


def get_ocr_engine(backend: str = "paddleocr", device: str = "gpu") -> BaseOCREngine:
    if backend not in ENGINES:
        raise ValueError(f"invalid OCR backend: '{backend}' (available: {sorted(ENGINES)})")
    return ENGINES[backend](device=device)


# =============================================================================
# 5) BUILD THE CACHE (resumable: skips images already done)
# =============================================================================
def build_ocr_cache(images: Dict[str, str], engine: BaseOCREngine, cache_path: str,
                    save_every: int = 50, limit_images: Optional[int] = None) -> Dict[str, Any]:
    """
    OCR the images {image_name: path} that are missing from the cache, then save. Intermediate save every `save_every` images.
    Existing cache from a DIFFERENT backend/model -> error (two OCR sets are never mixed in one file).
    """
    cache = load_ocr_cache(cache_path)
    if cache["format"] != CACHE_FORMAT:
        raise ValueError(f"{cache_path} uses the old format -> use a new file for the v2 cache")
    if cache["images"]:
        old = cache.get("engine_info") or {}
        for k in ("paddleocr", "det_model", "rec_model", "lang"):
            if old.get(k) != engine.info.get(k):
                raise ValueError(f"{cache_path} was built with {k}={old.get(k)}, current engine has {engine.info.get(k)} "
                                 f"-> use a different cache file")
    cache["backend"] = engine.backend
    cache["engine_info"] = engine.info
    todo = [(k, p) for k, p in sorted(images.items()) if k not in cache["images"]]
    if limit_images is not None:
        todo = todo[:limit_images]
    print(f"[OCR] {engine.backend}: {len(images)} images needed | already present {len(images) - len(todo) if limit_images is None else 'n/a'} "
          f"| will OCR {len(todo)}", flush=True)
    timing = cache.setdefault("timing", {})
    t_run = time.time()
    n_err_run = 0
    for i, (key, path) in enumerate(todo, 1):
        t0 = time.time()
        try:
            cache["images"][key] = engine.read(path)
        except Exception as e:                       # record the error to avoid endless OCR retries; attach_ocr blocks if > 1%
            cache["images"][key] = {"lines": [], "error": f"{type(e).__name__}: {e}"[:300]}
            print(f"[OCR] error {key}: {e}", flush=True)
            n_err_run += 1
            if n_err_run == i == min(FAIL_FAST_N, len(todo)):
                raise RuntimeError(f"the first {i} images all failed -> OCR installation error, NOT saved to the cache. Last error: {e}")
        timing["images"] = timing.get("images", 0) + 1
        timing["sec"] = round(timing.get("sec", 0.0) + time.time() - t0, 2)
        if i % save_every == 0:
            save_ocr_cache(cache, cache_path)
            el = time.time() - t_run
            print(f"[OCR] {i}/{len(todo)} | {el / i:.2f} s/image | ~{el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    save_ocr_cache(cache, cache_path)
    sec = timing.get("sec", 0.0) / max(timing.get("images", 1), 1)
    print(f"[OCR] done. Cache: {cache_path} ({len(cache['images'])} images, mean {sec:.2f} s/image)", flush=True)
    return cache


def images_of(files: List[str], image_dir: str) -> Dict[str, str]:
    """Set of unique images referenced by the data files."""
    from src.data.vivqa_dataset import load_vivqa
    out: Dict[str, str] = {}
    for f in files:
        for s in load_vivqa(f, image_dir=image_dir):
            out.setdefault(os.path.basename(s["image_path"]), s["image_path"])
    return out


# =============================================================================
# 6) OFFLINE TESTS
# =============================================================================
def _selftest() -> None:
    import tempfile
    # pure function
    assert poly_to_box([[10, 5], [40, 6], [41, 20], [9, 19.6]]) == [9, 5, 41, 20]
    boxes = [[60, 12, 90, 22], [0, 10, 50, 20], [0, 40, 30, 50], [35, 41, 80, 52]]
    assert sort_reading_order(boxes) == [1, 0, 2, 3], sort_reading_order(boxes)
    fake = {"rec_texts": ["CẤM ĐỖ XE", " ", "24/24"], "rec_scores": [0.98, 0.5, 0.71],
            "rec_polys": [[[0, 0], [9, 0], [9, 4], [0, 4]]] * 3}
    ls = lines_from_paddle3(fake)
    assert [x["text"] for x in ls] == ["CẤM ĐỖ XE", "24/24"] and ls[0]["box"] == [0, 0, 9, 4]
    assert lines_from_paddle3({"rec_texts": [], "rec_scores": [], "rec_polys": []}) == []
    try:
        lines_from_paddle3({"rec_texts": ["a"], "rec_scores": [], "rec_polys": []})
        raise AssertionError("inconsistent result not blocked")
    except ValueError:
        pass
    e = {"lines": [{"text": "AAAA", "conf": 0.9}, {"text": "BB", "conf": 0.2}, {"text": "CCCC", "conf": None}]}
    assert lines_to_texts(e, None) == (["AAAA", "BB", "CCCC"], False)
    assert lines_to_texts(e, None, min_conf=0.5) == (["AAAA", "CCCC"], False)
    assert lines_to_texts(e, 9) == (["AAAA", "BB"], True)              # 4 + 3 + 2 = 9 fits exactly, CCCC is truncated
    assert lines_to_texts(e, 2) == (["AA"], True)
    assert lines_to_texts({"lines": []}, 600) == ([], False)

    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "img")
        os.makedirs(img)
        recs = []
        for i in range(6):
            open(os.path.join(img, f"{i % 4}.jpg"), "wb").close()
            recs.append({"question_id": f"q{i}", "question": f"hỏi {i}?", "answers": ["a"], "image": f"{i % 4}.jpg"})
        data = os.path.join(td, "d.json")
        json.dump(recs, open(data, "w", encoding="utf-8"), ensure_ascii=False)
        ims = images_of([data], img)
        assert sorted(ims) == ["0.jpg", "1.jpg", "2.jpg", "3.jpg"]
        cpath = os.path.join(td, "ocr", "mock.json")
        eng = MockOCREngine()
        c = build_ocr_cache(ims, eng, cpath, save_every=2, limit_images=3)
        assert len(c["images"]) == 3 and c["backend"] == "mock" and c["format"] == CACHE_FORMAT
        c = build_ocr_cache(ims, eng, cpath, save_every=2)               # resume: OCR only the missing images
        assert len(c["images"]) == 4 and c["timing"]["images"] == 4
        other = MockOCREngine(); other.info = {"engine": "mock", "rec_model": "khác"}
        try:
            build_ocr_cache(ims, other, cpath)
            raise AssertionError("mixing a different engine into the same cache not blocked")
        except ValueError:
            pass
        # attach OCR
        from src.data.vivqa_dataset import load_vivqa
        samples = load_vivqa(data, image_dir=img)
        cfg = {"prompting": {"mode": "ocr"}}
        st = setup_ocr_prompting(cfg, samples, cpath, template="v1", max_chars=600, min_conf=0.5)
        assert samples[0]["ocr_texts"] == ["MOCK 0.jpg"] and st["pct_samples_with_text"] == 100.0
        assert cfg["prompting"]["ocr"]["backend"] == "mock" and cfg["prompting"]["ocr"]["min_conf"] == 0.5
        sha1 = st["subset_sha256"]
        # the cache grows with UNUSED images -> the run fingerprint does not change
        cc = load_ocr_cache(cpath)
        cc["images"]["9.jpg"] = {"lines": [{"text": "x", "conf": 1.0}]}
        save_ocr_cache(cc, cpath)
        st2 = setup_ocr_prompting({"prompting": {"mode": "ocr"}}, load_vivqa(data, image_dir=img), cpath)
        assert st2["subset_sha256"] == sha1
        # image missing from the cache -> error
        cc["images"].pop("3.jpg")
        save_ocr_cache(cc, cpath)
        try:
            attach_ocr(load_vivqa(data, image_dir=img), load_ocr_cache(cpath), 600)
            raise AssertionError("image without OCR not blocked")
        except KeyError:
            pass
        # failed images > 1% -> blocked
        cc["images"]["3.jpg"] = {"lines": [], "error": "boom"}
        save_ocr_cache(cc, cpath)
        try:
            attach_ocr(load_vivqa(data, image_dir=img), load_ocr_cache(cpath), 600)
            raise AssertionError("high OCR error rate not blocked")
        except ValueError:
            pass
        # old cache format {image: [strings]} is still readable
        legacy = os.path.join(td, "legacy.json")
        json.dump({"0.jpg": ["A", " "]}, open(legacy, "w", encoding="utf-8"))
        assert load_ocr_cache(legacy)["images"]["0.jpg"]["lines"] == [{"text": "A", "conf": None}]
        try:
            setup_ocr_prompting({"prompting": {"mode": "ocr"}}, [], cpath, template="v9")
            raise AssertionError("unknown template not blocked")
        except ValueError:
            pass
    # W11: broken engine (every image fails) -> stop after FAIL_FAST_N images; the on-disk cache contains NO failed image
    class _Broken(MockOCREngine):
        def read(self, image_path):
            raise RuntimeError("ConvertPirAttribute2RuntimeAttribute not support")
    with tempfile.TemporaryDirectory() as td:
        ims = {}
        for i in range(30):
            p = os.path.join(td, f"{i}.jpg")
            open(p, "wb").close()
            ims[f"{i}.jpg"] = p
        cp = os.path.join(td, "ocr", "x.json")
        try:
            build_ocr_cache(ims, _Broken(), cp, save_every=50)
            raise AssertionError("does not stop when the engine is broken")
        except RuntimeError:
            pass
        assert not load_ocr_cache(cp)["images"], "broken image written into the cache"
        build_ocr_cache(dict(list(ims.items())[:3]), MockOCREngine(), cp)      # fewer images than N, engine fine -> run normally
        assert len(load_ocr_cache(cp)["images"]) == 3
    print("ocr fail-fast OK", flush=True)
    # W14 R-EXIF: image with a rotation flag -> the crop image and the detection image are the SAME rotated image; normal image -> old path
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        p_rot, p_ok = os.path.join(td, "r.jpg"), os.path.join(td, "n.jpg")
        ex = Image.Exif(); ex[274] = 6
        Image.new("RGB", (400, 300), "white").save(p_rot, exif=ex)
        Image.new("RGB", (400, 300), "white").save(p_ok)
        im, tmp = oriented_image(p_rot)
        assert exif_orientation_of(p_rot) == 6 and im.size == (300, 400) and tmp and tmp.endswith(".png")
        assert Image.open(tmp).size == (300, 400) and exif_orientation_of(tmp) == 1
        os.remove(tmp)
        im2, tmp2 = oriented_image(p_ok)
        assert im2.size == (400, 300) and tmp2 is None and exif_orientation_of(p_ok) == 1
    print("ocr exif fix OK", flush=True)
    assert sorted(ENGINES) == ["mock", "paddledet_vietocr", "paddleocr"]
    print("ocr SELFTEST OK", flush=True)


# =============================================================================
# 7) CLI
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Build the OCR cache (v2) for ViTextVQA / ViVQA")
    ap.add_argument("--dataset", choices=sorted(DATASET_DIRS))
    ap.add_argument("--files", nargs="+", help="Data file name in data/<dataset>/ (e.g. dev_subset300_seed42.json)")
    ap.add_argument("--backend", default="paddleocr", choices=sorted(ENGINES))
    ap.add_argument("--device", default="gpu", help="gpu | gpu:0 | cpu")
    ap.add_argument("--drive_root", default=DEFAULT_DRIVE_ROOT)
    ap.add_argument("--image_dir", default=None, help="Image folder (default: copy/extract to /content as in run_baseline)")
    ap.add_argument("--cache", default=None, help="Override the cache path (default data/<dataset>/ocr/<backend>.json)")
    ap.add_argument("--limit_images", type=int, default=None, help="Only OCR N missing images (speed measurement)")
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    if not a.dataset or not a.files:
        ap.error("--dataset and --files are required (unless --selftest)")
    if a.image_dir is None:
        from src.eval.run_baseline import prepare_images
        a.image_dir = prepare_images(a.dataset, a.drive_root)
    files = [f if os.path.isabs(f) else os.path.join(a.drive_root, DATASET_DIRS[a.dataset], f) for f in a.files]
    imgs = images_of(files, a.image_dir)
    missing = [p for p in imgs.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are not on disk, e.g. {missing[0]}")
    engine = get_ocr_engine(a.backend, device=a.device)
    print(f"[OCR] engine: {json.dumps(engine.info, ensure_ascii=False)}", flush=True)
    build_ocr_cache(imgs, engine, a.cache or default_cache_path(a.drive_root, a.dataset, a.backend),
                    save_every=a.save_every, limit_images=a.limit_images)


if __name__ == "__main__":
    main()
