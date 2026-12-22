"""Quick check of a running server: the paths should bend toward the goal. Also measures the latency.

    envs/socialnav/bin/python vlm_server/check_server.py [--image street.jpg]
"""

import argparse
import base64
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:18765")
parser.add_argument("--image", help="a street photo, otherwise a grey image is used")
args = parser.parse_args()

image = Image.open(args.image).convert("RGB") if args.image else Image.new("RGB", (640, 480), (120, 120, 120))
buf = io.BytesIO()
image.save(buf, format="JPEG")
frames = [base64.b64encode(buf.getvalue()).decode()] * 5
history = [[0, -4], [0, -3], [0, -2], [0, -1], [0, 0]]      # walking forward


def predict(goal, num_samples=8):
    body = json.dumps({"images": frames, "history": history, "goal": goal, "num_samples": num_samples, "seed": 0})
    with urllib.request.urlopen(args.url + "/predict", data=body.encode(), timeout=60) as r:
        return np.array(json.loads(r.read())["samples"])


for name, goal in (("ahead", [0, 10]), ("left", [-7, 7]), ("right", [7, 7])):
    x, y = predict(goal)[:, -1].mean(axis=0)
    print(f"goal {name:5s}: path ends {x:+.2f} steps to the right, {y:.2f} ahead")

for n in (1, 8):
    times = []
    for _ in range(10):
        start = time.perf_counter()
        predict([0, 10], n)
        times.append(time.perf_counter() - start)
    print(f"{n} sample(s): {1000 * np.median(times):.0f} ms")
