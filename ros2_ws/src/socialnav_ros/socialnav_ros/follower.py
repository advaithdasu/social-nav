"""Turns a short path into a velocity command (pure pursuit)."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PathFollower:
    max_vx: float = 1.4
    max_wz: float = 1.0
    turning: bool = False       # currently turning around to face the goal

    def command(self, path, goal):
        """path: (K, 2) points and goal: (2,), both in the robot frame. Returns (vx, wz)."""
        goal_dist = float(np.linalg.norm(goal))
        if goal_dist < 0.5:
            self.turning = False
            return 0.0, 0.0

        # facing the wrong way: turn toward the goal first
        bearing = math.atan2(goal[1], goal[0])
        if abs(bearing) > math.radians(60):
            self.turning = True
        elif abs(bearing) < math.radians(15):
            self.turning = False
        if self.turning:
            return 0.0, math.copysign(0.7, bearing)

        # a short path means slow down, and a very short one means stop
        reach = float(np.linalg.norm(path[-1]))
        if reach < 0.35:
            return 0.0, 0.0
        far = np.flatnonzero(np.linalg.norm(path, axis=1) >= 0.6)
        x, y = path[far[0]] if len(far) else path[-1]
        error = math.atan2(y, x)
        wz = max(-self.max_wz, min(self.max_wz, 1.5 * error))
        vx = self.max_vx * math.cos(error) ** 2 if abs(error) < math.radians(60) else 0.0
        vx *= min(1.0, reach / 0.8)
        if goal_dist < 1.5:
            vx *= max(0.3, goal_dist / 1.5)
        return vx, wz
