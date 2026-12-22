"""Writes scenarios/<name>.yaml: the robot's route through a SidewalkBench scene, and the people on it.

    python scene_tools/make_scenario.py city_block

The scenarios in the repo were made with this. For a new one, add an entry to SCENES. Places are given in sidewalk
coordinates: s is the distance along the route in metres, and d the distance to its left.
"""

import argparse
import json
import math
import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROBOT_SPEED = 1.25      # m/s and s, to work out when the robot will be where
ROBOT_DELAY = 6.0

# centerline: which of the scene's centerlines to follow. Several can be joined with +, for example over a crosswalk,
#             and :r walks one backwards.
# start, length: where the robot starts on it, and how far it walks
# people_line: the part of the centerline (relative to the start) that people walk on, and the spacing of its points.
#              It is longer than the route so that they have somewhere to come from.
# people: "toward" and "along" walk against or with the robot and are placed so that it meets them at s. "from" and "to"
#         cut their path short where it would run into something. "stand" people stay at s and face `face` (radians
#         from the route's direction).
#
# Most of these sidewalks are only 1.5 m wide. Spot keeps 0.9 m away from people, so it can only pass someone who
# doesn't make way at a driveway or a crosswalk, and most meetings are placed there.
SCENES = {
    # around two corners of a city block, with litter, street trees and parking meters
    "city_block": {
        "folder": "9am", "centerline": "centerline_0", "start": 320, "length": 175,
        "people_line": (-25, 200, 0.5),
        "people": [
            {"toward": 30, "d": 0.5, "speed": 1.3},
            {"along": 46, "d": -0.45, "speed": 0.6},
            {"stand": 41, "d": 2.5, "face": 1.4},
            {"stand": 41.8, "d": 2.7, "face": -1.9},
            {"toward": 62, "d": 0.6, "speed": 1.2},
            {"stand": 86, "d": -1.0, "face": 1.6},
            {"toward": 110, "d": -0.5, "speed": 1.1},
            {"toward": 110, "d": 0.2, "speed": 1.1},
            {"stand": 120, "d": 1.2, "face": 3.0},
            {"toward": 148, "d": 0.4, "speed": 1.3},
        ],
    },
    # over three crosswalks at a junction in Beverly Hills
    "crosswalks": {
        "folder": "beverly_hills_intersection",
        "centerline": "centerline_1+centerline_5+centerline_2:r+centerline_8+centerline_9+centerline_4",
        "start": 0, "length": 97, "people_line": (0, 108, 2.5),
        "people": [
            {"toward": 23, "d": 0.5, "speed": 1.2},
            {"toward": 24.5, "d": -2.3, "speed": 1.1, "from": 29, "to": 16},
            {"stand": 35, "d": 2.6, "face": -2.4},
            {"stand": 47.5, "d": 1.5, "face": 0.4},
            {"toward": 60, "d": 0.6, "speed": 1.3},
            {"along": 65, "d": -1.6, "speed": 0.7, "from": 52, "to": 86},
            {"toward": 80, "d": 0.3, "speed": 1.2},
            {"toward": 81, "d": -2.2, "speed": 1.2, "from": 87, "to": 74},
            {"stand": 95, "d": 2.4, "face": 3.0},
        ],
    },
    # a narrow sidewalk between lawns
    "residential": {
        "folder": "dark", "centerline": "centerline_0", "start": 122, "length": 100, "people_line": (0, 130, 2.5),
        "people": [
            {"toward": 25, "d": 0.85, "speed": 1.2},
            {"stand": 36, "d": 1.4, "face": -1.6},
            {"toward": 48, "d": 0.85, "speed": 1.2},
            {"stand": 64, "d": -1.4, "face": 1.2},
            {"stand": 64.8, "d": -1.5, "face": 2.6},
            {"toward": 76, "d": 0.85, "speed": 1.2},
        ],
    },
    # down a street that drops 3 m
    "hill": {
        "folder": "hill", "centerline": "centerline_0", "start": 25, "length": 100, "people_line": (0, 130, 2.5),
        "people": [
            {"along": 27, "d": -0.5, "speed": 0.6, "from": 18, "to": 33},
            {"stand": 29, "d": -2.4, "face": 1.8},
            {"toward": 50, "d": 0.8, "speed": 1.2, "from": 56, "to": 46},
            {"stand": 62, "d": 1.4, "face": -1.6},
            {"toward": 77, "d": 0.85, "speed": 1.2, "to": 72},
            {"toward": 93, "d": 0.8, "speed": 1.2, "to": 88},
            {"toward": 94, "d": 0.9, "speed": 1.2, "to": 89.5},
            {"stand": 95, "d": -2.2, "face": 2.4},
        ],
    },
}


class Line:
    """A polyline measured by the distance along it, going straight on past both ends."""

    def __init__(self, points, s_first=0.0):
        self.pts = np.asarray(points, dtype=float)
        seg = np.diff(self.pts, axis=0)
        length = np.linalg.norm(seg, axis=1)
        self.dir = seg / length[:, None]
        self.s = s_first + np.concatenate([[0.0], np.cumsum(length)])

    def at(self, s, d=0.0):
        """The point at (s, d) and the direction there."""
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.dir) - 1))
        u = self.dir[i]
        return self.pts[i] + (s - self.s[i]) * u + d * np.array([-u[1], u[0]]), math.atan2(u[1], u[0])


def join_centerlines(centerlines, spec):
    """Points of one centerline, or of several walked one after the other. Returns them and whether they form a loop.

    Going from a sidewalk onto a crosswalk, the sidewalk is left where the crosswalk's end is nearest. After the
    crosswalk, the next sidewalk is joined at its nearest point.
    """
    lines = {c["id"]: c for c in centerlines}
    out = None
    for item in spec.split("+"):
        name, _, flag = item.partition(":")
        pts = np.asarray(lines[name]["xy"], dtype=float)
        if flag == "r":
            pts = pts[::-1]
        if out is None:
            out = pts
        elif lines[name].get("crosswalk"):
            to_first, to_last = (np.linalg.norm(out - pts[k], axis=1) for k in (0, -1))
            if to_last.min() < to_first.min():
                pts, to_first = pts[::-1], to_last
            out = np.vstack([out[:to_first.argmin() + 1], pts])
        else:
            out = np.vstack([out, pts[np.linalg.norm(pts - out[-1], axis=1).argmin():]])
    if "+" not in spec and lines[spec.partition(":")[0]].get("closed"):
        return np.vstack([out, out[:1]]), True
    return out, False


def cut(points, closed, start, end, spacing):
    """The part of a centerline between two distances along it, with a point every `spacing` metres."""
    def resample(pts, s_new):
        s_pts = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return np.stack([np.interp(s_new, s_pts, pts[:, k]) for k in (0, 1)], axis=1)

    total = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if not closed and (start < 0 or end > total):
        raise SystemExit(f"the centerline is only {total:.0f} m long, {start} to {end} doesn't fit")
    s = np.append(np.arange(start, end, 0.5), end)
    fine = resample(points, s % total if closed else s)     # this also cuts the corners where lines were joined
    length = float(np.linalg.norm(np.diff(fine, axis=0), axis=1).sum())
    return resample(fine, np.append(np.arange(0.0, length, spacing), length))


def place_person(p, line, last_s, route_length):
    """One entry of `people` as a path, a speed and a start time."""
    if "stand" in p:
        xy, heading = line.at(p["stand"], p["d"])
        heading += p["face"]
        # the simulator needs a path to know which way they face
        path = [xy, xy + 0.05 * np.array([math.cos(heading), math.sin(heading)])]
        return {"path": np.round(path, 3).tolist(), "speed": 1.0, "start_delay": 0.0}

    toward = "toward" in p
    meet_s = p["toward"] if toward else p["along"]
    meet_t = ROBOT_DELAY + meet_s / ROBOT_SPEED
    sign = -1 if toward else 1
    start, delay = meet_s - sign * p["speed"] * meet_t, 0.0
    earliest = p.get("from", last_s if toward else -math.inf)
    if (earliest - start) * sign > 0:       # would start too far out, so start there later instead
        start, delay = earliest, meet_t - abs(meet_s - earliest) / p["speed"]
    end = p.get("to", -6.0 if toward else route_length + 15.0)
    s = np.linspace(start, end, max(2, int(abs(end - start)) + 1))
    return {"path": [np.round(line.at(x, p["d"])[0], 3).tolist() for x in s], "speed": p["speed"],
            "start_delay": round(delay, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SCENES)
    name = parser.parse_args().name
    cfg = SCENES[name]
    folder = os.path.join(ROOT, "splats", cfg["folder"])

    with open(os.path.join(folder, "centerlines.json")) as f:
        points, closed = join_centerlines(json.load(f)["centerlines"], cfg["centerline"])
    start, length = cfg["start"], cfg["length"]
    first, last, spacing = cfg["people_line"]
    people_line = Line(cut(points, closed, start + first, start + last, spacing), s_first=first)
    route_line = Line(np.round(cut(points, closed, start, start + last, 2.5), 3))
    goal = np.round(route_line.at(length)[0], 3).tolist()
    route = [p.tolist() for p, s in zip(route_line.pts, route_line.s) if 0 < s < length - 1]

    with np.load(os.path.join(folder, "semantic_grid_0p1m.npz")) as grid:
        origin, cell = grid["origin_xy"].reshape(2), float(grid["resolution_m"].reshape(-1)[0])
        height, walkable = grid["semantic_z"], grid["walkable"].astype(bool)

    def ground(xy):
        col, row = np.floor((np.asarray(xy) - origin) / cell).astype(int)
        return float(height[row, col])

    x, y = route_line.pts[0]
    dx, dy = np.diff(cut(points, closed, start, start + 2, 2.0), axis=0)[0]
    lowest = np.nanmin(np.where(walkable, height, np.nan))
    ground_z = math.floor((lowest - 0.5) * 10) / 10         # safety plane, below everything
    highest = max(ground(p) for p in route_line.pts)
    scenario = {
        "name": name,
        "seed": 0,
        "scene": {"usdz": f"splats/{cfg['folder']}/scene.usdz", "collider": f"splats/{cfg['folder']}/collider.usdc",
                  "sidewalk_grid": f"splats/{cfg['folder']}/semantic_grid_0p1m.npz",
                  "ground_z": ground_z, "ray_top": round(highest + 1.0 - ground_z, 2)},
        "robot": {"start": [float(x), float(y), round(math.atan2(dy, dx), 4)], "start_z": round(ground((x, y)), 3)},
        "goal": goal,
        "timeout_s": int(2 * length + 40),
        "clutter": f"{name}_clutter.json",
        "route": route,
        "pedestrians": [place_person(p, people_line, float(people_line.s[-1]), length) for p in cfg["people"]],
    }
    path = os.path.join(ROOT, "scenarios", f"{name}.yaml")
    with open(path, "w") as f:
        f.write(f"# Made by scene_tools/make_scenario.py: {length} m, {len(cfg['people'])} people\n")
        yaml.safe_dump(scenario, f, sort_keys=False, default_flow_style=None, width=120)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
