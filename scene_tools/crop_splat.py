"""Crops a scene's gs.ply to the part around a scenario's route, so that it fits in memory.

    python scene_tools/crop_splat.py city_block

Keeps everything within --radius metres of the robot's and the pedestrians' paths. To keep the view from ending in
black, it also keeps the far background, and a random part of what is in between, drawn a bit larger.
"""

import argparse
import os

import numpy as np
import yaml
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAR = 100.0                     # m, where the background starts
MID_SCALE = 1.5
MAX_GAUSSIANS = 2 ** 24 - 1     # Isaac Sim silently drops any more than this


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    parser.add_argument("--radius", type=float, default=30.0)
    parser.add_argument("--min-opacity", type=float, default=0.02)
    parser.add_argument("--mid-fraction", type=float, default=0.15, help="how much to keep of the part in between")
    args = parser.parse_args()

    with open(os.path.join(ROOT, "scenarios", f"{args.scenario}.yaml")) as f:
        sc = yaml.safe_load(f)
    folder = os.path.join(ROOT, os.path.dirname(sc["scene"]["usdz"]))
    paths = [[sc["robot"]["start"][:2], *sc["route"], sc["goal"]]] + [p["path"] for p in sc["pedestrians"]]
    points = np.vstack([np.asarray(p) for p in paths])      # at most 2.5 m apart

    ply = PlyData.read(os.path.join(folder, "gs.ply"), mmap="r")
    data = ply["vertex"].data
    dist, _ = cKDTree(points).query(np.stack([data["x"], data["y"]], axis=1), distance_upper_bound=FAR, workers=-1)
    near, far = dist <= args.radius, np.isinf(dist)
    mid = ~near & ~far & (np.random.default_rng(0).random(len(data)) < args.mid_fraction)
    visible = data["opacity"] > np.log(args.min_opacity / (1 - args.min_opacity))       # stored before the sigmoid
    keep = (near | far | mid) & visible

    out = data[keep]
    for axis in ("scale_0", "scale_1", "scale_2"):          # stored as logarithms
        out[axis][mid[keep]] += np.float32(np.log(MID_SCALE))
    path = os.path.join(folder, "gs_crop.ply")
    PlyData([PlyElement.describe(out, "vertex")]).write(path)
    print(f"wrote {path}: kept {len(out)} of {len(data)} gaussians")
    if len(out) > MAX_GAUSSIANS:
        print(f"that is more than the {MAX_GAUSSIANS} Isaac Sim can load, use a smaller --radius or --mid-fraction")


if __name__ == "__main__":
    main()
