"""Diagnostic: how much does the goal input steer SocialNav's waypoints?

For a few real CityWalker samples, keep images + history fixed and sweep the goal
direction (and distance), printing the heading of the predicted path end. Also
tries a zero (stationary) history and goal-distance scaling. Run against a live server.
"""

import argparse
import json

import numpy as np
from PIL import Image

from smoke_test import call


def heading_deg(wp):
    end = np.asarray(wp)[-1]
    return float(np.degrees(np.arctan2(end[0], end[1])))  # 0 = forward, + = right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18765")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--samples", type=int, nargs="+", default=[0, 300, 900, 2000])
    a = ap.parse_args()
    lines = open(a.jsonl).read().splitlines()
    for idx in a.samples:
        rec = json.loads(lines[idx])
        m = rec["messages"][1]
        imgs = [Image.open(p).convert("RGB") for p in rec["images"]]
        iw = np.asarray(m["input_waypoints"], np.float32)
        hist, goal = iw[:5], iw[5]
        gt_h = heading_deg(m["gt_waypoints"])
        print(f"== sample {idx}: goal={np.round(goal, 2).tolist()} (|g|={np.linalg.norm(goal):.1f}), gt heading {gt_h:+.1f}")
        base = heading_deg(call(a.url, imgs, hist, goal)["waypoints"])
        print(f"   original goal          -> heading {base:+6.1f}")
        for name, hist_v in [("real hist", hist), ("zero hist", np.zeros_like(hist))]:
            row = []
            for ang in (-90, -45, 0, 45, 90):
                for dist in (5.0, 15.0):
                    g = dist * np.array([np.sin(np.radians(ang)), np.cos(np.radians(ang))])
                    h = heading_deg(call(a.url, imgs, hist_v, g)["waypoints"])
                    row.append(f"{ang:+d}@{dist:.0f}:{h:+5.1f}")
            print(f"   {name}: " + "  ".join(row))


if __name__ == "__main__":
    main()
