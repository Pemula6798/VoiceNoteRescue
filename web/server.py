"""Server lokal VoiceNote Rescue.

Menjalankan web di http://127.0.0.1:8000 dan menyediakan API:
  GET  /api/status   -> daftar model (Wiener selalu ada; model DL bila checkpoint ada)
  POST /api/enhance  -> body: WAV 16 kHz mono (PCM16), query ?model=<id>; balasan: WAV hasil
  GET  /api/results  -> isi results/summary.json (papan hasil evaluasi)

Hanya butuh numpy untuk Wiener filter. PyTorch baru di-import ketika model deep
learning dipilih, jadi web tetap bisa dipakai sebelum training selesai.

Pemakaian:
  python web/server.py                 # default 127.0.0.1:8000
  python web/server.py --port 8080 --device cuda
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import traceback
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import Enhancer, wiener_enhance  # noqa: E402  (PyTorch baru di-import saat model DL dipakai)

SR = 16000
MAX_SECONDS = 300
ARCHS = ["wave_unet", "crn", "dccrn"]
SCENARIOS = ["random", "nccl"]
LABELS = {"wiener": "Wiener filter", "wave_unet": "Wave-U-Net", "crn": "CRN", "dccrn": "DCCRN"}
SCEN_LABELS = {"random": "Random-mixed", "nccl": "NCCL"}

ARGS = None
_ENHANCERS: dict[str, object] = {}
_LOCK = threading.Lock()


def checkpoint_path(arch: str, scenario: str) -> Path:
    return ROOT / "checkpoints" / f"{arch}_{scenario}" / "best.pt"


def list_models() -> list[dict]:
    models = [{"id": "wiener", "arch": "wiener", "scenario": None, "available": True}]
    for arch in ARCHS:
        for sc in SCENARIOS:
            models.append(
                {"id": f"{arch}_{sc}", "arch": arch, "scenario": sc,
                 "available": checkpoint_path(arch, sc).exists()}
            )
    return models


def device_name() -> str:
    if ARGS and ARGS.device != "auto":
        return ARGS.device
    try:
        import torch  # noqa: F401

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def get_enhancer(model_id: str):
    """Muat checkpoint sekali, lalu simpan di cache."""
    with _LOCK:
        if model_id not in _ENHANCERS:
            arch, sc = model_id.rsplit("_", 1)
            _ENHANCERS[model_id] = Enhancer.from_checkpoint(checkpoint_path(arch, sc), device=device_name())
        return _ENHANCERS[model_id]


def read_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError("Hanya WAV PCM 16-bit yang diterima.")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != SR:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def wav_bytes(x: np.ndarray) -> bytes:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def log_message(self, fmt, *args):  # log ringkas
        sys.stderr.write("[web] " + (fmt % args) + "\n")

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, obj, code=200):
        def fix(v):  # NaN/Inf tidak valid di JSON browser
            if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
                return None
            if isinstance(v, dict):
                return {k: fix(x) for k, x in v.items()}
            if isinstance(v, list):
                return [fix(x) for x in v]
            return v

        body = json.dumps(fix(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            return self._json({"device": device_name(), "sample_rate": SR, "models": list_models()})
        if path == "/api/results":
            f = ROOT / "results" / "summary.json"
            data = {}
            if f.exists():
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            return self._json({"rows": data.get("rows", []), "set": data.get("set")})
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/enhance":
            return self._json({"error": "Alamat tidak dikenal."}, 404)
        model_id = parse_qs(url.query).get("model", ["wiener"])[0]
        valid = {m["id"]: m for m in list_models()}
        if model_id not in valid:
            return self._json({"error": f"Model '{model_id}' tidak dikenal."}, 400)
        if not valid[model_id]["available"]:
            return self._json({"error": "Checkpoint model ini belum ada. Latih model dulu atau pilih Wiener filter."}, 409)
        n = int(self.headers.get("Content-Length", 0))
        if n <= 44 or n > (MAX_SECONDS + 5) * SR * 2 + 1024:
            return self._json({"error": "Ukuran file tidak valid. Maksimal 5 menit audio."}, 413)
        try:
            x = read_wav(self.rfile.read(n))
            t0 = time.perf_counter()
            if model_id == "wiener":
                y = wiener_enhance(x)
                label = LABELS["wiener"]
            else:
                y = get_enhancer(model_id)(x)
                arch, sc = model_id.rsplit("_", 1)
                label = f"{LABELS[arch]}, {SCEN_LABELS[sc]}"
            ms = (time.perf_counter() - t0) * 1000.0
        except ImportError:
            return self._json({"error": "PyTorch belum terpasang. Jalankan pip install torch."}, 500)
        except Exception as e:  # tampilkan pesan yang bisa ditindaklanjuti
            traceback.print_exc()
            return self._json({"error": f"Gagal memproses audio: {e}"}, 500)

        body = wav_bytes(y)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Process-Ms", f"{ms:.1f}")
        self.send_header("X-Model-Label", label)
        self.end_headers()
        self.wfile.write(body)


def main():
    global ARGS
    p = argparse.ArgumentParser(description="Server lokal VoiceNote Rescue")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ARGS = p.parse_args()
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    print(f"VoiceNote Rescue berjalan di http://{ARGS.host}:{ARGS.port}  (Ctrl+C untuk berhenti)")
    avail = [m["id"] for m in list_models() if m["available"]]
    print("Model tersedia:", ", ".join(avail))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
