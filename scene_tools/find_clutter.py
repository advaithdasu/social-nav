"""Finds the things on a sidewalk (litter, boxes, poles, trees, walls) and writes scenarios/<name>_clutter.json.

    python scene_tools/find_clutter.py city_block

The collision mesh is too coarse for litter, so this looks at the Gaussian splat itself: wherever there are enough
opaque gaussians between 6 and 90 cm above the ground, there is a thing. Each one is saved as a set of circles.
"""

import argparse
import json
import math
import os

import numpy as np
import yaml
from plyfile import PlyData
from scipy.ndimage import label
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RADIUS = 3.0                    # m, how far from the route to look
CELL = 0.05                     # m, grid for grouping gaussians into things
GROUND_CELL = 0.5
MIN_HEIGHT, MAX_HEIGHT = 0.06, 0.9
MIN_TOP = 0.09                  # anything lower than this is ignored, mostly weeds
MIN_CELLS = 6


def densest_height(z, guess, band):
    """The height within `band` of the guess that most gaussians are at, or the guess if there are only a few."""
    z = z[np.abs(z - guess) < band]
    if len(z) < 15:
        return guess
    count, edges = np.histogram(z, bins=np.arange(guess - band, guess + band + 0.02, 0.02))
    peak = edges[count.argmax()] + 0.01
    return float(np.median(z[np.abs(z - peak) < 0.03]))


def height_above_ground(points, route, start_z):
    """Follows the ground along the route from the start, then finds it in every 0.5 m cell near that height. That way
    walls, cars and trees aren't mistaken for the ground."""
    origin = points[:, :2].min(axis=0)
    cells = np.floor((points[:, :2] - origin) / GROUND_CELL).astype(int)
    order = np.lexsort(cells.T)
    cells, z = cells[order], points[order, 2]
    first = np.flatnonzero(np.r_[True, np.any(np.diff(cells, axis=0), axis=1)])
    by_cell = {tuple(cells[i]): zs for i, zs in zip(first, np.split(z, first[1:]))}

    along, guess = [], start_z
    for p in route:
        zs = by_cell.get(tuple(np.floor((p - origin) / GROUND_CELL).astype(int)), np.zeros(0))
        guess = densest_height(zs, guess, 0.15)
        along.append(guess)
    ground = {}
    for cell, zs in by_cell.items():
        center = origin + (np.array(cell) + 0.5) * GROUND_CELL
        nearest = np.linalg.norm(route - center, axis=1).argmin()
        ground[cell] = densest_height(zs, along[nearest], 0.3)
    height = np.empty(len(points))
    height[order] = z - np.array([ground[tuple(c)] for c in cells])
    return height


def cover(points, r):
    """Circles of radius r around some of the points, so that together they cover all of them."""
    circles = []
    while len(points):
        circles.append([round(float(points[0][0]), 3), round(float(points[0][1]), 3), r])
        points = points[np.linalg.norm(points - points[0], axis=1) > r]
    return circles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    name = parser.parse_args().scenario
    with open(os.path.join(ROOT, "scenarios", f"{name}.yaml")) as f:
        sc = yaml.safe_load(f)

    corners = np.array([sc["robot"]["start"][:2], *sc["route"], sc["goal"]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
    s_fine = np.arange(0.0, s[-1], 0.2)
    route = np.stack([np.interp(s_fine, s, corners[:, k]) for k in (0, 1)], axis=1)
    tree = cKDTree(route)

    ply = PlyData.read(os.path.join(ROOT, os.path.dirname(sc["scene"]["usdz"]), "gs.ply"), mmap="r")
    data = ply["vertex"].data
    points = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(float)
    opaque = np.array(data["opacity"]) > math.log(0.4 / 0.6)        # stored before the sigmoid
    dist, _ = tree.query(points[:, :2], distance_upper_bound=RADIUS + 0.5, workers=-1)
    points = points[opaque & np.isfinite(dist)]

    origin = points[:, :2].min(axis=0)
    height = height_above_ground(points, route, sc["robot"]["start_z"])
    band = (height > MIN_HEIGHT) & (height < MAX_HEIGHT)
    points, height = points[band], height[band]
    ij = np.floor((points[:, :2] - origin) / CELL).astype(int)
    count, top = np.zeros(ij.max(axis=0) + 1, dtype=int), np.zeros(ij.max(axis=0) + 1)
    np.add.at(count, tuple(ij.T), 1)
    np.maximum.at(top, tuple(ij.T), height)

    items = []
    groups, n = label(count >= 2, structure=np.ones((3, 3)))        # cells that touch, also diagonally
    cells = np.argwhere(groups)
    group_of = groups[tuple(cells.T)]
    for g in range(1, n + 1):
        c = cells[group_of == g]
        h = float(np.percentile(top[tuple(c.T)], 90))
        xy = origin + (c + 0.5) * CELL
        dist, nearest = tree.query(xy)
        if len(c) < MIN_CELLS or h < MIN_TOP or dist.min() > RADIUS:
            continue
        items.append({"s": round(float(s_fine[nearest[dist.argmin()]]), 1), "h": round(h, 2),
                      "circles": cover(xy[dist <= RADIUS], 0.06 if h < 0.3 else 0.12)})
    items.sort(key=lambda item: item["s"])
    path = os.path.join(ROOT, "scenarios", f"{name}_clutter.json")
    with open(path, "w") as f:
        f.write('{"items": [\n' + ",\n".join(json.dumps(item) for item in items) + "\n]}\n")
    print(f"wrote {path}: {len(items)} things")


if __name__ == "__main__":
    main()
