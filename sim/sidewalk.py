"""Where the sidewalk is, from the semantic grid that comes with each SidewalkBench scene."""

import math

import numpy as np


class SidewalkMap:
    """Top-down grid of the scene. Sidewalks and crosswalks count as walkable. Row = y, column = x."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.origin = np.asarray(z["origin_xy"], dtype=float).reshape(2)
            self.cell = float(np.asarray(z["resolution_m"]).reshape(-1)[0])
            self.walkable = z["sidewalk"].astype(bool) | z["semantic_crosswalk"].astype(bool)

    def is_walkable(self, p):
        col = math.floor((p[0] - self.origin[0]) / self.cell)
        row = math.floor((p[1] - self.origin[1]) / self.cell)
        rows, cols = self.walkable.shape
        return bool(0 <= row < rows and 0 <= col < cols and self.walkable[row, col])

    def corridor(self, route, step=0.5, max_width=4.0, res=0.05):
        """Every `step` metres along the route, how far the sidewalk reaches to the left and to the right.
        Returns {"center": [[x, y], ...], "left": [...], "right": [...]} in metres."""
        route = np.asarray(route, dtype=float)
        center, widths = [], {"left": [], "right": []}
        for a, b in zip(route[:-1], route[1:]):
            length = float(np.linalg.norm(b - a))
            if length < 1e-6:
                continue
            along = (b - a) / length
            normal = np.array([-along[1], along[0]])
            for s in np.arange(0.0, length, step):
                c = a + s * along
                for side, sign in (("left", 1.0), ("right", -1.0)):
                    n = 0
                    while self.is_walkable(c) and n * res < max_width \
                            and self.is_walkable(c + sign * (n + 1) * res * normal):
                        n += 1
                    widths[side].append(round(n * res, 3))
                center.append(np.round(c, 3).tolist())
        center.append(np.round(route[-1], 3).tolist())
        for w in widths.values():
            w.append(w[-1])
        return {"center": center, **widths}
