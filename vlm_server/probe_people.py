"""Diagnostic: does SocialNav react to a person in front of the robot?

Reads the head-camera shots written by `go2_sim.py --ped-probe` (no person, then one standing
person at several spots ahead) and asks a live server about each, with the robot standing still
(five copies of the frame, zero history, as in SocialNav's own stationary-start augmentation) and a
goal straight ahead. Each shot also goes in mirrored left-right. Several flow-noise seeds are averaged.

Printed per shot, against the no-person shot: the end of the predicted path in ROS ego axes
(x forward, y left, metres), how far it moved sideways, and whether that move is away from the person.
A model that sees the person should shorten or bend its path when someone is close ahead, and the
mirrored shot should bend the other way.

  python vlm_server/probe_people.py demos/runs/<run>/ped_probe [--url http://127.0.0.1:18765]
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageOps

from smoke_test import call

STEP_SCALE = 0.5  # metres per step unit, as socialnav_client uses


def path_end(url, img, seeds, goal_m):
    """Mean end of the predicted path, ROS ego frame (x forward, y left), metres."""
    ends = []
    for s in seeds:
        wp = np.asarray(call(url, [img] * 5, np.zeros((5, 2)), goal_m, seed=s)["waypoints"])
        ends.append([wp[-1, 1] * STEP_SCALE, -wp[-1, 0] * STEP_SCALE])   # model (X right, Y fwd) -> ROS
    return np.mean(ends, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe_dir")
    ap.add_argument("--url", default="http://127.0.0.1:18765")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--goal-m", type=float, default=10.0, help="goal distance straight ahead (m)")
    ap.add_argument("--square", type=int, default=0,
                    help="centre-crop each shot to a square and resize to this many pixels (the CityWalker teleop "
                         "frames SocialNav is evaluated on are 400 x 400); 0 = as rendered")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(a.probe_dir, "index.json")))
    seeds = range(a.seeds)
    goal_m = [0.0, a.goal_m / STEP_SCALE]
    rows = []
    base = base_m = None
    for shot in idx["shots"]:
        img = Image.open(os.path.join(a.probe_dir, shot["image"])).convert("RGB")
        if a.square:
            w, h = img.size
            m = min(w, h)
            img = img.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((a.square, a.square))
        end = path_end(a.url, img, seeds, goal_m)
        end_m = path_end(a.url, ImageOps.mirror(img), seeds, goal_m)
        end_m = np.array([end_m[0], -end_m[1]])   # mirror back, so both should match if the model is symmetric
        if shot["ego_xy"] is None:
            base, base_m = end, end_m
        rows.append((shot, end, end_m))
    print(f"no person: path end x={base[0]:.2f} y={base[1]:+.2f} m (mirrored, flipped back: y={base_m[1]:+.2f})")
    print(f"{'person at (x, y)':>18} {'end x':>6} {'end y':>6} {'dy':>6} {'dx':>6} {'dy mirrored':>11}  away?")
    out = []
    for shot, end, end_m in rows:
        if shot["ego_xy"] is None:
            continue
        px, py = shot["ego_xy"]
        dy, dx = end[1] - base[1], end[0] - base[0]
        dy_m = end_m[1] - base_m[1]
        away = "-" if abs(dy) < 0.05 else ("yes" if np.sign(dy) != np.sign(py or dy) else "no")
        if py == 0.0 and abs(dy) >= 0.05:
            away = "sidestep"
        print(f"{f'({px:.1f}, {py:+.1f})':>18} {end[0]:6.2f} {end[1]:+6.2f} {dy:+6.2f} {dx:+6.2f} {dy_m:+11.2f}  {away}")
        out.append({"person_xy": [px, py], "end_xy": end.round(3).tolist(), "d_lateral_m": round(float(dy), 3),
                    "d_forward_m": round(float(dx), 3), "d_lateral_mirrored_m": round(float(dy_m), 3)})
    name = "socialnav_response" + (f"_sq{a.square}" if a.square else "") + ".json"
    with open(os.path.join(a.probe_dir, name), "w") as fh:
        json.dump({"baseline_end_xy": base.round(3).tolist(), "seeds": a.seeds, "shots": out}, fh, indent=2)


if __name__ == "__main__":
    main()
