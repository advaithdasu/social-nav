"""Local planner that keeps close to SocialNav's heading but goes around people and things on the sidewalk.

It works in sidewalk coordinates: s is the distance along the sidewalk's centerline and d the offset to its left.
Each candidate path moves over to some offset d and then continues parallel to the sidewalk, at one of three speeds.
Every candidate is rolled out for 4.5 s against people walking on at constant velocity, the clutter map and the
sidewalk's edges, and the cheapest one wins. With nothing in the way, that is the one closest to SocialNav's heading.
"""

import math
from dataclasses import dataclass

import numpy as np

from .geometry import wrap

SPEED = 1.4                 # m/s, full walking speed
SPEEDS = (1.0, 0.6, 0.4)    # fractions of it to try, the last is slow enough to wait behind someone strolling
HORIZON, DT = 4.5, 0.15     # s
OFFSETS = np.arange(-20, 21) * 0.15     # m

PERSON_MIN = 0.9            # m between centres, never closer than this
PERSON_SOFT = 1.35          # ... and preferably not closer than this
CLUTTER_MIN = 0.38          # m from the robot's centre to the edge of a thing (its feet reach about 0.25 m out)
CLUTTER_SOFT = 0.6
EDGE_MARGIN = 0.45          # m from the robot's centre to the edge of the sidewalk
STOP_WITHIN = 1.2           # s, wait if even the best path runs into someone this soon

# cost weights
W_CONTACT = 40.0            # per second too close to a person or thing
W_PERSON = 12.0             # per second inside the soft distance, times how far inside squared
W_CLUTTER = 12.0
W_EDGE = 25.0
W_TRACK = 1.5               # per metre away from the line SocialNav asked for
W_CENTER = 0.15             # per metre away from the centerline
W_SWITCH = 0.8              # per metre away from the previous plan's offset
W_SLOW = 5.0


@dataclass
class Plan:
    path: np.ndarray        # (K, 2) world positions
    offset: float           # chosen offset d
    speed: float            # fraction of full speed, 0 = wait
    turn: float             # rad between the plan and the heading that was asked for, + = left


def clutter_circles(items):
    """(M, 3) circles x, y, r from a clutter map. Spot's body passes over things lower than 0.3 m, and only the
    feet have to miss them, so those can be passed 0.1 m closer."""
    circles = [[x, y, r - (0.1 if item["h"] < 0.3 else 0.0)] for item in items for x, y, r in item["circles"]]
    return np.array(circles, dtype=float).reshape(-1, 3)


def fill_gaps(width, k=4):
    """Fill narrow dips in the sidewalk's width. They are holes in the map, for example around a manhole cover."""
    def slide(a, f):
        return f(np.lib.stride_tricks.sliding_window_view(np.pad(a, k, mode="edge"), 2 * k + 1), axis=1)
    return slide(slide(width, np.max), np.min)


class Corridor:
    """The sidewalk's centerline and its width to either side."""

    def __init__(self, center, left, right):
        center = np.asarray(center, dtype=float)
        keep = np.r_[True, np.linalg.norm(np.diff(center, axis=0), axis=1) > 1e-6]
        center, left, right = center[keep], np.asarray(left)[keep], np.asarray(right)[keep]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
        self.s = np.union1d(s, np.arange(0.0, s[-1], 0.25))
        self.center = np.stack([np.interp(self.s, s, center[:, k]) for k in (0, 1)], axis=1)
        self.left = fill_gaps(np.interp(self.s, s, left))
        self.right = fill_gaps(np.interp(self.s, s, right))
        # average the direction over 2 m, so it doesn't jump at corners
        seg = np.diff(self.center, axis=0)
        yaw = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
        window = self.s[:, None] + np.linspace(-1.0, 1.0, 9)
        self.yaw = np.interp(window, 0.5 * (self.s[1:] + self.s[:-1]), yaw).mean(axis=1)

    def heading(self, s):
        return np.interp(s, self.s, self.yaw)

    def to_world(self, s, d):
        """World points at (s, d). Past the end, the sidewalk is assumed to go straight on."""
        yaw, over = self.heading(s), np.maximum(s - self.s[-1], 0.0)
        x = np.interp(s, self.s, self.center[:, 0]) + over * np.cos(yaw) - d * np.sin(yaw)
        y = np.interp(s, self.s, self.center[:, 1]) + over * np.sin(yaw) + d * np.cos(yaw)
        return np.stack([x, y], axis=-1)

    def from_world(self, p, near_s=None):
        """(s, d) of a point. near_s limits the search to 6 m around it, for routes that turn back on themselves."""
        a, seg = self.center[:-1], np.diff(self.center, axis=0)
        length = np.linalg.norm(seg, axis=1)
        t = np.clip(((p - a) * seg).sum(axis=1) / length ** 2, 0.0, 1.0)
        dist = np.linalg.norm(p - a - t[:, None] * seg, axis=1)
        s = self.s[:-1] + t * length
        if near_s is not None and (np.abs(s - near_s) <= 6.0).any():
            dist = np.where(np.abs(s - near_s) <= 6.0, dist, np.inf)
        s = float(s[dist.argmin()])
        yaw = self.heading(s)
        dx, dy = p - self.to_world(np.array([s]), np.zeros(1))[0]
        return s, float(-dx * math.sin(yaw) + dy * math.cos(yaw))


class LocalPlanner:
    def __init__(self, corridor, clutter=()):
        self.corridor = corridor
        self.clutter = np.asarray(clutter, dtype=float).reshape(-1, 3)
        self.offset = None      # of the previous plan
        self.s = None

    def plan(self, robot, yaw, want_dir, people, velocities):
        """robot: position, yaw: where it is heading, want_dir: the world heading to stay close to.
        people, velocities: (P, 2) arrays."""
        cor = self.corridor
        robot = np.asarray(robot, dtype=float)
        s0, d0 = cor.from_world(robot, self.s)
        self.s = s0

        # candidates: every offset at every speed. Paths are smooth shifts from d0 to the target offset that start
        # in the direction the robot is already walking, so that a new plan carries on with the last one.
        target = np.tile(OFFSETS, len(SPEEDS))
        speed = np.repeat(SPEEDS, len(OFFSETS))
        t = np.arange(DT, HORIZON + 1e-9, DT)
        walked = SPEED * speed[:, None] * t
        shift_len = np.maximum(1.5, 2.2 * np.abs(target - d0))[:, None]
        u = np.clip(walked / shift_len, 0.0, 1.0)
        slope = math.tan(np.clip(wrap(yaw - cor.heading(s0)), -0.6, 0.6))
        d = d0 + (target - d0)[:, None] * u * u * (3 - 2 * u) + slope * shift_len * u * (1 - u) ** 2
        # moving sideways leaves less distance for walking along the sidewalk
        step = np.diff(walked, axis=1, prepend=0.0)
        side = np.diff(d, axis=1, prepend=d0)
        s = s0 + np.cumsum(np.sqrt(np.maximum(step ** 2 - side ** 2, (0.5 * step) ** 2)), axis=1)
        xy = cor.to_world(s, d)                                         # (candidates, times, 2)

        cost, hits_person_soon = self._people_cost(xy, t, robot, np.asarray(people, dtype=float).reshape(-1, 2),
                                                   np.asarray(velocities, dtype=float).reshape(-1, 2))
        cost += self._clutter_cost(xy, robot) + self._edge_cost(s, d)

        # stay near the line SocialNav asked for: its heading for 2 m, then along the sidewalk
        lean = math.sin(np.clip(wrap(want_dir - cor.heading(s0)), -math.pi / 3, math.pi / 3))
        cost += W_TRACK * np.abs(d - (d0 + lean * np.minimum(walked, 2.0))).mean(axis=1)
        cost += W_CENTER * np.abs(target) + W_SLOW * (1 - speed)
        if self.offset is not None:
            cost += W_SWITCH * np.abs(target - self.offset)

        i = int(cost.argmin())
        self.offset = float(target[i])
        far = min(int((np.linalg.norm(xy[i] - robot, axis=1) < 0.8).sum()), len(t) - 1)
        dx, dy = xy[i, far] - robot
        return Plan(path=xy[i], offset=self.offset, speed=0.0 if hits_person_soon[i] else float(speed[i]),
                    turn=float(wrap(math.atan2(dy, dx) - want_dir)))

    @staticmethod
    def _people_cost(xy, t, robot, people, velocities):
        reach = HORIZON * (SPEED + np.linalg.norm(velocities, axis=1)) + 2.0
        near = np.linalg.norm(people - robot, axis=1) < reach
        people, velocities = people[near], velocities[near]
        if not len(people):
            return np.zeros(len(xy)), np.zeros(len(xy), dtype=bool)
        future = people + t[:, None, None] * velocities                 # (times, people, 2)
        dist = np.linalg.norm(xy[:, :, None] - future, axis=-1)         # (candidates, times, people)
        # if someone is already too close, moving away is fine but getting closer isn't
        now = np.linalg.norm(people - robot, axis=1)
        hit = (dist < np.minimum(PERSON_MIN, now - 0.02)).any(axis=2)
        cost = DT * (W_CONTACT * hit.sum(axis=1)
                     + W_PERSON * (np.clip(PERSON_SOFT - dist, 0, None) ** 2).sum(axis=(1, 2)))
        return cost, hit[:, t <= STOP_WITHIN].any(axis=1)

    def _clutter_cost(self, xy, robot):
        dist = np.linalg.norm(self.clutter[:, :2] - robot, axis=1)
        near = self.clutter[dist < SPEED * HORIZON + 1.0]
        if not len(near):
            return np.zeros(len(xy))
        now = (np.linalg.norm(near[:, :2] - robot, axis=1) - near[:, 2]).min()
        gap = (np.linalg.norm(xy[:, :, None] - near[:, :2], axis=-1) - near[:, 2]).min(axis=2)
        soft = np.clip((CLUTTER_SOFT - gap) / CLUTTER_SOFT, 0, None) ** 2
        return DT * (W_CONTACT * (gap < min(CLUTTER_MIN, now - 0.02)).sum(axis=1) + W_CLUTTER * soft.sum(axis=1))

    def _edge_cost(self, s, d):
        left = np.interp(s, self.corridor.s, self.corridor.left) - EDGE_MARGIN
        right = np.interp(s, self.corridor.s, self.corridor.right) - EDGE_MARGIN
        over = np.maximum(np.maximum(d - left, -right - d), 0.0)
        # where the sidewalk is too narrow for both margins, aim for the middle
        over = np.where(left + right < 0, np.abs(d - 0.5 * (left - right)), over)
        return DT * W_EDGE * np.minimum(over, 0.5).sum(axis=1)


def to_waypoints(plan, robot, n=5):
    """The start of a plan as n evenly spaced waypoints. The follower sets its speed by how far away the last one is,
    so a slower plan gets a shorter path."""
    line = np.vstack([robot, plan.path])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if plan.speed == 1.0:
        reach = 1.4
    else:
        reach = 0.25 + 0.8 * plan.speed if plan.speed > 0 else 0.2
    q = np.linspace(reach / n, reach, n)
    return np.stack([np.interp(q, s, line[:, k]) for k in (0, 1)], axis=1)
