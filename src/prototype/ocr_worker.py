"""
ocr_worker.py — OCR running in a SEPARATE PROCESS for the prototype (W13 step 7).

Problem (W08, notebooks 10/19): `paddlepaddle-gpu` ships its own CUDA/NCCL libraries. Loading Paddle GPU in the same process
as torch + Qwen2.5-VL easily breaks each other's libraries. The OCR cache of every eval run was built in a SEPARATE session (without
transformers), with Paddle GPU 3.3.1 + VietOCR — the environment proven to work.

Method: the interface + Qwen run in the main process; OCR runs in a child process that keeps the engine loaded
(PaddleDetVietOCREngine from src/data/ocr.py — the SAME engine that built the cache), talking over stdin/stdout with one JSON
object per line. The main process does not import paddle.

Protocol (one JSON line per message; reply lines carry the PROTO_PREFIX prefix to separate them from log output mixed into stdout):
    child  -> parent : @@OCR@@ {"ready": true, "info": {...engine.info}, "backend": ...}
    parent -> child  : {"id": 1, "image": "/path/a.jpg"}
    child  -> parent : @@OCR@@ {"id": 1, "ok": true, "result": {"w","h","lines"}, "sec": 0.42}
                       @@OCR@@ {"id": 1, "ok": false, "error": "..."}
    parent -> child  : {"quit": true}
Everything Paddle/VietOCR prints (including from C) is redirected to stderr -> a log file, never mixed into the protocol channel.

Manual run (check the engine):  python -m src.prototype.ocr_worker --backend paddledet_vietocr --device gpu
Offline test:                   python -m src.prototype.ocr_worker --selftest     (mock engine, real child process)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

PROTO_PREFIX = "@@OCR@@ "
WORKER_VERSION = "ocr-worker-v1"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Engine fields that determine the OCR result — must match the cache used at eval time (as in the notebook 19 rule)
ENGINE_MUST_MATCH = ("paddleocr", "det_model", "rec_model", "vietocr_config", "lang")
REF_MANIFEST = os.path.join(REPO_ROOT, "experiments", "W11_ocr_cache_vivqa", "ocr_cache_manifest.json")


# =============================================================================
# 1) CHILD-PROCESS SIDE
# =============================================================================
def _worker_main(backend: str, device: str, noise: bool = False) -> int:
    # Protocol channel = a copy of the original fd 1; afterwards fd 1 points to stderr -> library print/log output cannot break the protocol
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj: Dict[str, Any]) -> None:
        proto.write(PROTO_PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
        proto.flush()

    from src.data.ocr import get_ocr_engine
    try:
        if noise:
            print("NOISE: libraries print clutter to stdout while loading the model")
            os.write(1, b"NOISE from C-level write\n")
        engine = get_ocr_engine(backend, device=device)
    except Exception as e:                                   # loading a broken engine -> report to the parent, then exit
        send({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return 1
    send({"ready": True, "backend": backend, "device": device, "info": engine.info,
          "worker": WORKER_VERSION, "pid": os.getpid()})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            send({"id": None, "ok": False, "error": "dòng không phải JSON"})
            continue
        if msg.get("quit"):
            break
        rid, path = msg.get("id"), msg.get("image")
        t0 = time.time()
        try:
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"image {path} not found")
            if noise:
                print(f"NOISE: reading {os.path.basename(path)}")
            res = engine.read(path)
            send({"id": rid, "ok": True, "result": res, "sec": round(time.time() - t0, 4)})
        except Exception as e:
            send({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}", "sec": round(time.time() - t0, 4)})
    return 0


# =============================================================================
# 2) PARENT-PROCESS SIDE
# =============================================================================
class OCRWorkerError(RuntimeError):
    pass


class OCRWorkerClient:
    """Start the OCR child process, send images, receive OCR lines. Safe to call from multiple threads (serialising lock).

    Spawn / wait_ready can be separated: `wait_ready=False` only creates the child process (so Qwen can load in parallel),
    then call `wait_ready()` when needed. The default `wait_ready=True` = the old behaviour (wait for readiness immediately).
    """

    def __init__(self, backend: str = "paddledet_vietocr", device: str = "gpu", python: Optional[str] = None,
                 log_path: Optional[str] = None, start_timeout: float = 900.0, read_timeout: float = 180.0,
                 noise: bool = False, wait_ready: bool = True):
        self.backend, self.device = backend, device
        self.read_timeout = read_timeout
        self.start_timeout = start_timeout
        self.log_path = log_path or os.path.join(tempfile.gettempdir(), "vivqa_ocr_worker.log")
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)   # W13: log folder missing -> create it
        self._log = open(self.log_path, "a", encoding="utf-8")
        cmd = [python or sys.executable, "-u", "-m", "src.prototype.ocr_worker", "--serve",
               "--backend", backend, "--device", device] + (["--noise"] if noise else [])
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("FLAGS_allocator_strategy", "auto_growth")   # Paddle does not pre-allocate most of Qwen's VRAM
        self._spawn_wall = time.time()
        self._ready_wall: Optional[float] = None
        self._ready = False
        self.info: Dict[str, Any] = {}
        self.pid = None
        self._proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self._log, text=True, encoding="utf-8", bufsize=1)
        self._q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._lock = threading.Lock()
        self._next_id = 0
        if wait_ready:
            self.wait_ready(start_timeout)

    def wait_ready(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Wait for the ready line from the worker. Idempotent if already ready."""
        if self._ready:
            return {"ready": True, "info": self.info, "pid": self.pid}
        hello = self._get(timeout if timeout is not None else self.start_timeout, "khởi động OCR")
        if not hello.get("ready"):
            tail = self.log_tail()
            self.close()
            raise OCRWorkerError(f"OCR failed to start: {hello.get('error')}\n{tail}")
        if self._ready_wall is None:
            self._ready_wall = time.time()
        self.info = hello.get("info") or {}
        self.pid = hello.get("pid")
        self._ready = True
        return hello

    def _pump(self) -> None:
        for line in self._proc.stdout:                       # accept only protocol lines; other lines (if any) are ignored
            if line.startswith(PROTO_PREFIX):
                try:
                    msg = json.loads(line[len(PROTO_PREFIX):])
                    if isinstance(msg, dict) and "ready" in msg and self._ready_wall is None:
                        self._ready_wall = time.time()
                    self._q.put(msg)
                except json.JSONDecodeError:
                    pass
        self._q.put(None)                                    # stdout closed = the child process has died
    def _get(self, timeout: float, what: str) -> Dict[str, Any]:
        try:
            msg = self._q.get(timeout=timeout)
        except queue.Empty:
            raise OCRWorkerError(f"timed out after {timeout:.0f} s waiting for {what}\n{self.log_tail()}")
        if msg is None:
            raise OCRWorkerError(f"the OCR process has stopped (code {self._proc.poll()}) while {what}\n{self.log_tail()}")
        return msg

    def log_tail(self, n_chars: int = 2000) -> str:
        try:
            if not self._log.closed:
                self._log.flush()
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                return "--- log OCR (cuối) ---\n" + f.read()[-n_chars:]
        except OSError:
            return ""

    def read(self, image_path: str) -> Dict[str, Any]:
        """{"w","h","lines":[{"text","conf","box"}], "sec"}; image read error -> OCRWorkerError."""
        if not self._ready:
            self.wait_ready()
        with self._lock:
            if self._proc.poll() is not None:
                raise OCRWorkerError(f"the OCR process has stopped (code {self._proc.returncode})\n{self.log_tail()}")
            self._next_id += 1
            rid = self._next_id
            self._proc.stdin.write(json.dumps({"id": rid, "image": os.path.abspath(image_path)}, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            msg = self._get(self.read_timeout, f"OCR ảnh {os.path.basename(image_path)}")
            if msg.get("id") != rid:
                raise OCRWorkerError(f"protocol id mismatch: sent {rid}, received {msg.get('id')}")
            if not msg.get("ok"):
                raise OCRWorkerError(msg.get("error", "unknown error"))
            return {**msg["result"], "sec": msg.get("sec")}

    def lines(self, image_path: str) -> List[Dict[str, Any]]:
        """The `ocr_fn` form required by src.prototype.core.Backend."""
        return self.read(image_path)["lines"]

    def close(self) -> None:
        """Shut down the OCR child process (quit → wait → kill). Safe to call multiple times."""
        try:
            if self._proc.poll() is None and self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.write(json.dumps({"quit": True}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=20)
        except Exception:
            pass
        try:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5)
        except Exception:
            pass
        try:
            if not self._log.closed:
                self._log.close()
        except Exception:
            pass
    def __enter__(self) -> "OCRWorkerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def check_engine_matches_cache(info: Dict[str, Any], manifest_path: str = REF_MANIFEST) -> Dict[str, Any]:
    """Compare the OCR process's engine with the engine that built the cache (W11 record). Returns {"ok", "diff", "device_note"}."""
    with open(manifest_path, encoding="utf-8") as f:
        ref = json.load(f)["engine_info"]
    diff = {k: {"live": info.get(k), "cache": ref.get(k)} for k in ENGINE_MUST_MATCH if info.get(k) != ref.get(k)}
    note = None
    if info.get("device") != ref.get("device") or info.get("paddlepaddle") != ref.get("paddlepaddle"):
        note = (f"khác môi trường (chỉ ghi nhận): device {info.get('device')} vs {ref.get('device')}, "
                f"paddlepaddle {info.get('paddlepaddle')} vs {ref.get('paddlepaddle')}")
    return {"ok": not diff, "diff": diff, "device_note": note}


# =============================================================================
# 3) OFFLINE TESTS (mock engine, REAL child process)
# =============================================================================
def _selftest() -> None:
    from PIL import Image
    tmp = tempfile.mkdtemp(prefix="ocrw_")
    img = os.path.join(tmp, "a.jpg")
    Image.new("RGB", (64, 32), "white").save(img)
    log = os.path.join(tmp, "chua_co", "w.log")             # log folder does not exist yet (notebook 24 error, first attempt)
    with OCRWorkerClient(backend="mock", device="cpu", log_path=log, start_timeout=120, read_timeout=60,
                         noise=True) as c:
        assert c.info.get("engine") == "mock", c.info
        r1 = c.read(img)
        assert r1["lines"][0]["text"] == "MOCK a.jpg" and len(r1["lines"]) == 2, r1
        assert c.lines(img) == r1["lines"]
        try:
            c.read(os.path.join(tmp, "khong_co.jpg"))
            raise AssertionError("a missing image must raise an error")
        except OCRWorkerError as e:
            assert "not found" in str(e)
        assert c.read(img)["lines"] == r1["lines"]          # keep going after a failed image
        # several threads calling at once -> sequential lock, ids do not drift
        out: List[Any] = []
        ths = [threading.Thread(target=lambda: out.append(c.read(img)["lines"][0]["text"])) for _ in range(6)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        assert out == ["MOCK a.jpg"] * 6, out
        proc = c._proc
    with open(log, encoding="utf-8") as f:
        assert "NOISE" in f.read()                           # library logs go to a file, they do not break the protocol
    assert proc.poll() is not None, "the OCR process must be shut down after close()"
    # engine fails to load -> clear error, no hang
    try:
        OCRWorkerClient(backend="khong_ton_tai", device="cpu", log_path=log, start_timeout=60)
        raise AssertionError("a wrong backend must raise an error")
    except OCRWorkerError as e:
        assert "failed to start" in str(e)
    # compare the engine with the cache (W11 record in the repo)
    ref = json.load(open(REF_MANIFEST, encoding="utf-8"))["engine_info"]
    assert check_engine_matches_cache(dict(ref))["ok"]
    assert not check_engine_matches_cache({**ref, "det_model": "PP-OCRv5_server_det"})["ok"]
    assert check_engine_matches_cache({**ref, "device": "cpu"})["device_note"]
    # spawn, then wait_ready (in parallel with model loading)
    c2 = OCRWorkerClient(backend="mock", device="cpu", log_path=log, start_timeout=120, wait_ready=False)
    assert not c2._ready
    c2.wait_ready()
    assert c2._ready and c2.info.get("engine") == "mock"
    assert c2.read(img)["lines"][0]["text"] == "MOCK a.jpg"
    c2.close()
    assert c2._proc.poll() is not None
    print("✅ selftest ocr_worker OK (protocol, separated log channel, broken images, multithreading, process shutdown, engine = cache, spawn/wait_ready)")

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="run as the child process (called by OCRWorkerClient)")
    ap.add_argument("--backend", default="paddledet_vietocr")
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--noise", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    if a.serve:
        sys.exit(_worker_main(a.backend, a.device, a.noise))
    with OCRWorkerClient(backend=a.backend, device=a.device) as c:     # manual run: print the engine + check against the cache
        print(json.dumps(c.info, ensure_ascii=False, indent=1))
        print(check_engine_matches_cache(c.info))


if __name__ == "__main__":
    main()
