"""Smoke-test the running SocialNav server (Gate 3).

1. Synthetic: 5 grey frames, goal straight ahead / 90 deg right / 90 deg left
   -> report the waypoints and whether they bend the right way.
2. Optional real data: --jsonl a CityWalker-format jsonl (e.g. the teleop test split)
   -> per-sample max angle vs ground truth, same metric as utils/citywalker.py.
3. Latency over N requests.

Uses only the stdlib + numpy + PIL (runs in the VLM venv).
"""

import argparse
import base64
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image


def b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def call(url, images, history, goal, seed=0):
    body = json.dumps({"images": [b64(i) for i in images], "history": np.asarray(history).tolist(),
                       "goal": list(map(float, goal)), "seed": seed}).encode()
    req = urllib.request.Request(url + "/predict", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    if "error" in out:
        raise RuntimeError(out["error"])
    return out


def max_angle(pred, gt):
    pred, gt = np.asarray(pred), np.asarray(gt)
    cos = (pred * gt).sum(1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(gt, axis=1) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18765")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--latency-runs", type=int, default=20)
    a = ap.parse_args()

    grey = [Image.new("RGB", (640, 480), (120, 120, 120))] * 5
    hist = np.array([[0, -4], [0, -3], [0, -2], [0, -1], [0, 0]], np.float32)  # walking forward
    print("== synthetic (model frame: +X right, +Y forward, step units)")
    for name, goal in [("ahead", (0, 10)), ("right", (10, 0)), ("left", (-10, 0)), ("ahead-right", (6, 6))]:
        wp = np.asarray(call(a.url, grey, hist, goal)["waypoints"])
        end = wp[-1]
        print(f"  goal {name:12s} {goal} -> last wp ({end[0]:+.2f}, {end[1]:+.2f})  all={np.round(wp, 2).tolist()}")

    if a.jsonl:
        print(f"== real data: first {a.n} samples of {a.jsonl}")
        angles = []
        with open(a.jsonl) as fh:
            for i, line in enumerate(fh):
                if i >= a.n:
                    break
                rec = json.loads(line)
                m = rec["messages"][1]
                imgs = [Image.open(p).convert("RGB") for p in rec["images"]]
                iw = np.asarray(m["input_waypoints"], np.float32)
                out = call(a.url, imgs, iw[:5], iw[5])
                ang = max_angle(np.asarray(out["waypoints"]) * m["step_scale"], np.asarray(m["gt_waypoints"]) * m["step_scale"])
                angles.append(ang)
        print(f"  mean of per-sample max angle: {np.mean(angles):.2f} deg (median {np.median(angles):.2f}) over {len(angles)}")

    lat = []
    for _ in range(a.latency_runs):
        t0 = time.perf_counter()
        out = call(a.url, grey, hist, (0, 10))
        lat.append((time.perf_counter() - t0, out["latency_ms"] / 1000))
    lat = np.asarray(lat)
    print(f"== latency over {len(lat)}: round-trip median {np.median(lat[:, 0]) * 1000:.0f} ms, "
          f"model median {np.median(lat[:, 1]) * 1000:.0f} ms -> {1 / np.median(lat[:, 0]):.2f} Hz")


if __name__ == "__main__":
    main()
