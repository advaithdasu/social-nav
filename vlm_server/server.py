"""SocialNav inference server: POST /predict on 127.0.0.1 (stdlib HTTP, no extra deps).

Request  (JSON):
  {"images": [<base64 JPEG/PNG>, ...5, oldest first],
   "history": [[x, y], ...5],      # model frame (+X right, +Y forward), step units, last = [0, 0]
   "goal": [x, y],                 # model frame, step units
   "seed": 0}                      # optional
Response (JSON):
  {"waypoints": [[x, y], ...5], "latency_ms": float, "num_tokens": int, "server_time": float}

GET /health -> {"ok": true, "model": ..., "device": ..., "requests": n, "mean_latency_ms": ...}

Requests are served one at a time (a lock around the GPU), which is what a single
robot needs; concurrent callers simply queue.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from socialnav_infer import DEFAULT_PROMPT, SocialNavPredictor, default_paths  # noqa: E402


def decode_image(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


class State:
    predictor: SocialNavPredictor | None = None
    lock = threading.Lock()
    n = 0
    total_latency = 0.0
    model_path = ""
    device = ""


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet default access log
            pass

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                mean = state.total_latency / state.n * 1000 if state.n else None
                self._send(200, {"ok": state.predictor is not None, "model": state.model_path,
                                 "device": state.device, "requests": state.n, "mean_latency_ms": mean})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/predict":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length))
                images = [decode_image(b) for b in req["images"]]
                history = np.asarray(req["history"], dtype=np.float32)
                goal = np.asarray(req["goal"], dtype=np.float32)
                with state.lock:
                    pred = state.predictor.predict(images, history, goal, seed=req.get("seed"))
                    state.n += 1
                    state.total_latency += pred.latency_s
                self._send(200, {"waypoints": pred.waypoints.tolist(), "latency_ms": pred.latency_s * 1000,
                                 "num_tokens": pred.num_tokens, "server_time": time.time()})
            except Exception as exc:  # noqa: BLE001 - report to client
                self._send(400, {"error": repr(exc)})

    return Handler


def main():
    ckpt_default, repo_default = default_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("VLM_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VLM_PORT", "18765")))
    ap.add_argument("--model-path", default=ckpt_default)
    ap.add_argument("--repo", default=repo_default)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--flow-steps", type=int, default=5)
    ap.add_argument("--mem-fraction", type=float, default=float(os.environ.get("VLM_MEM_FRACTION", "0.6")))
    ap.add_argument("--image-width", type=int, default=448)
    ap.add_argument("--image-height", type=int, default=336)
    ap.add_argument("--prompt-file", default=None, help="Override the default prompt text")
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        sys.exit("refusing to bind to a non-loopback interface on a shared machine")

    import torch

    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, torch.device(args.device))

    prompt = DEFAULT_PROMPT
    if args.prompt_file:
        with open(args.prompt_file) as fh:
            prompt = fh.read().strip()

    state = State()
    state.model_path = args.model_path
    state.device = args.device
    t0 = time.time()
    state.predictor = SocialNavPredictor(args.model_path, args.repo, device=args.device,
                                         flow_steps=args.flow_steps, prompt=prompt,
                                         image_size=(args.image_width, args.image_height))
    print(f"[vlm_server] model loaded in {time.time() - t0:.1f}s", flush=True)

    # Warm-up so the first real request isn't slow.
    blank = Image.new("RGB", (args.image_width, args.image_height), (128, 128, 128))
    hist = np.zeros((5, 2), np.float32)
    for _ in range(2):
        p = state.predictor.predict([blank] * 5, hist, np.array([0.0, 10.0], np.float32), seed=0)
    print(f"[vlm_server] warm-up latency {p.latency_s * 1000:.0f} ms, tokens {p.num_tokens}", flush=True)
    if torch.cuda.is_available():
        print(f"[vlm_server] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[vlm_server] listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
