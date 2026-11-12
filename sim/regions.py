"""Top-down region map for a scene (Isaac-free, unit-tested in sim/tests/test_regions.py).

A splat has no semantics, so to measure whether the robot stays on the sidewalk you label the ground
by hand: polygons, rectangles and widened polylines in the world frame (x, y in metres, after the
splat's alignment transform). `go2_sim.py --preview` writes a top-down image plus the pixel -> world
mapping (preview_topdown.json) to draw them on.

Scenario block:

    regions:
      default: grass                   # kind of every point outside all shapes
      walkable: [sidewalk, path, crosswalk]
      shapes:                          # paint order: the last shape containing a point wins
        - {kind: road, rect: [-20, -9, 40, -2]}                      # x0, y0, x1, y1
        - {kind: sidewalk, polygon: [[-20, -2], [40, -2], [40, 1.5], [-20, 1.5]]}
        - {kind: path, points: [[2, 1], [3, 6.5], [7.5, 11.5]], width: 2.4}

Instead of (or under) the shapes, `grid:` reads a SidewalkBench-style semantic grid (an .npz with origin_xy,
resolution_m and 0/1 masks `semantic_crosswalk`, `sidewalk`, `curb`; row = y, column = x). Cells get the
kind crosswalk, sidewalk or curb, in that priority; everything else, and everything outside the grid, is
`default`. Shapes are painted over the grid. A relative grid path is resolved like scene.usdz (against $WORK).

    regions:
      grid: splats/sidewalkbench/ucla_sidewalk_backward/semantic_grid_0p1m.npz
      default: off_sidewalk
      walkable: [sidewalk, crosswalk]
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_WALKABLE = ("sidewalk", "path", "crosswalk")


class Shape:
    def __init__(self, d: dict):
        self.kind = str(d["kind"])
        if "rect" in d:
            x0, y0, x1, y1 = (float(v) for v in d["rect"])
            self.poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            self.points, self.width = None, None
        elif "polygon" in d:
            self.poly = np.asarray(d["polygon"], dtype=np.float64).reshape(-1, 2)
            if len(self.poly) < 3:
                raise ValueError(f"region polygon needs >= 3 points: {d}")
            self.points, self.width = None, None
        elif "points" in d:
            self.poly = None
            self.points = np.asarray(d["points"], dtype=np.float64).reshape(-1, 2)
            self.width = float(d["width"])
            if len(self.points) < 2:
                raise ValueError(f"region path needs >= 2 points: {d}")
        else:
            raise ValueError(f"region shape needs rect, polygon or points+width: {d}")

    def contains(self, p) -> bool:
        x, y = float(p[0]), float(p[1])
        if self.poly is not None:
            return _in_polygon(self.poly, x, y)
        return _dist_to_polyline(self.points, np.array([x, y])) <= self.width / 2


def _in_polygon(poly: np.ndarray, x: float, y: float) -> bool:
    """Even-odd rule; points on an edge count as inside."""
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if _on_segment(x0, y0, x1, y1, x, y):
            return True
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _on_segment(x0, y0, x1, y1, x, y, eps=1e-9) -> bool:
    cross = (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
    return (abs(cross) <= eps * max(1.0, math.hypot(x1 - x0, y1 - y0))
            and min(x0, x1) - eps <= x <= max(x0, x1) + eps and min(y0, y1) - eps <= y <= max(y0, y1) + eps)


def _dist_to_polyline(pts: np.ndarray, p: np.ndarray) -> float:
    best = math.inf
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


GRID_KINDS = ("crosswalk", "sidewalk", "curb")                   # index 1, 2, 3 in KindGrid.kinds; 0 = default
GRID_MASKS = ("semantic_crosswalk", "sidewalk", "curb")          # the npz mask of each, same order


class KindGrid:
    """A semantic grid (see the module docstring) reduced to one small kind index per cell."""

    def __init__(self, path: str):
        with np.load(path, allow_pickle=False) as z:
            self.origin = np.asarray(z["origin_xy"], dtype=np.float64).reshape(2)
            self.res = float(np.asarray(z["resolution_m"]).reshape(-1)[0])
            shape = z[GRID_MASKS[1]].shape
            self.kinds = np.zeros(shape, dtype=np.uint8)
            for i in reversed(range(len(GRID_MASKS))):            # paint low priority first
                if GRID_MASKS[i] in z.files:
                    self.kinds[z[GRID_MASKS[i]].astype(bool)] = i + 1

    def kind_at(self, p) -> str | None:
        j = math.floor((float(p[0]) - self.origin[0]) / self.res)
        i = math.floor((float(p[1]) - self.origin[1]) / self.res)
        if 0 <= i < self.kinds.shape[0] and 0 <= j < self.kinds.shape[1] and self.kinds[i, j]:
            return GRID_KINDS[self.kinds[i, j] - 1]
        return None


class RegionMap:
    """Point -> region kind, plus which kinds count as walkable."""

    def __init__(self, cfg: dict):
        self.shapes = [Shape(s) for s in cfg.get("shapes", [])]
        self.grid = KindGrid(cfg["grid"]) if cfg.get("grid") else None
        self.default = str(cfg.get("default", "unlabelled"))
        self.walkable = tuple(cfg.get("walkable", DEFAULT_WALKABLE))

    def kind_at(self, p) -> str:
        for s in reversed(self.shapes):
            if s.contains(p):
                return s.kind
        if self.grid is not None:
            return self.grid.kind_at(p) or self.default
        return self.default

    def is_walkable(self, p) -> bool:
        return self.kind_at(p) in self.walkable

    def walkable_fraction_on_segment(self, a, b, n: int = 200) -> float:
        a, b = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
        pts = a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]
        return float(np.mean([self.is_walkable(p) for p in pts]))
