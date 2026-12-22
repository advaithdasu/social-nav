"""The parts of the simulation that don't need Isaac Sim, so they can be unit-tested anywhere."""

import json
import math
import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONTACT_DIST = 0.8      # m between robot and person centres (Spot's footprint 0.55 + a person's 0.25)
FOOT_REACH = 0.2        # m from the robot's centre to clutter that counts as touching it


# ------------------------------------------------------------------ scenario

def load_scenario(path, seed=None):
    """Read a scenario yaml, resolve its file paths and add some random variation to the pedestrians."""
    with open(path) as f:
        sc = yaml.safe_load(f)
    if seed is not None:
        sc["seed"] = seed
    for key in ("usdz", "collider", "sidewalk_grid"):
        sc["scene"][key] = os.path.join(ROOT, sc["scene"][key])
    with open(os.path.join(os.path.dirname(path), sc["clutter"])) as f:
        sc["clutter"] = json.load(f)

    rng = np.random.default_rng(sc["seed"])
    for p in sc["pedestrians"]:
        p["speed"] *= 1.0 + 0.1 * rng.uniform(-1, 1)
        p["start_delay"] = max(0.0, p["start_delay"] + rng.uniform(0, 1))
    return sc


class RouteCarrot:
    """Goal point a few metres ahead of the robot along the route.

    Progress only moves forward, and is only searched near the last position, so a route that passes close to
    itself can't make the goal jump.
    """

    def __init__(self, points, lookahead=4.0, window=8.0):
        self.pts = np.asarray(points, dtype=float)
        self.seg_len = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.lookahead = lookahead
        self.window = window
        self.s = 0.0

    def point_at(self, s):
        return np.array([np.interp(s, self.cum, self.pts[:, k]) for k in (0, 1)])

    def update(self, xy):
        """Move progress up to the robot's position and return the goal point."""
        lo, hi = self.s - 2.0, self.s + self.window
        best_dist, best_s = math.inf, self.s
        for k, length in enumerate(self.seg_len):
            if self.cum[k + 1] < lo or self.cum[k] > hi or length < 1e-6:
                continue
            a, b = self.pts[k], self.pts[k + 1]
            t = np.clip(np.dot(xy - a, b - a) / length ** 2, 0.0, 1.0)
            s = float(np.clip(self.cum[k] + t * length, lo, hi))
            dist = np.linalg.norm(xy - self.point_at(s))
            if dist < best_dist:
                best_dist, best_s = dist, s
        self.s = max(self.s, best_s)
        return self.point_at(self.s + self.lookahead)


# ------------------------------------------------------------------ pedestrians

class Walker:
    """A scripted pedestrian who walks a fixed path at a constant speed and doesn't make way for the robot.

    They only stop when the robot is right in front of them, and step around it if it hasn't moved for a while.
    Any other avoiding has to come from the robot.
    """

    LOOK_AHEAD = 1.3     # m, notice the robot this close in front ...
    LOOK_SIDE = 0.8      # ... and this far to the side
    STOP_AHEAD = 1.0     # stop if it is this close in front ...
    STOP_SIDE = 0.6      # ... and this close to the walking line
    PATIENCE = 2.0       # s to wait before stepping around
    SIDESTEP = 0.9       # m
    SIDE_SPEED = 0.5     # m/s

    def __init__(self, path, speed, start_delay=0.0):
        self.pts = np.asarray(path, dtype=float)
        seg = np.diff(self.pts, axis=0)
        self.cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
        self.headings = np.arctan2(seg[:, 1], seg[:, 0])
        self.speed = speed
        self.delay = start_delay
        self.standing = self.cum[-1] < 0.2      # someone who just stands there has a 5 cm path
        self.walk_time = 0.0
        self.last_t = 0.0
        self.offset = 0.0                       # sidestep, + = left
        self.side = 0.0
        self.waited = 0.0
        self.xy, self.heading, _ = self._on_path()

    def _on_path(self):
        s = 0.0 if self.standing else (self.walk_time - self.delay) * self.speed
        moving = 0.0 < s < self.cum[-1]
        s = min(max(s, 0.0), self.cum[-1])
        i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.headings) - 1)
        xy = np.array([np.interp(s, self.cum, self.pts[:, k]) for k in (0, 1)])
        return xy, float(self.headings[i]), moving

    def step(self, t, robot_xy):
        """Advance to time t and return the new position."""
        dt, self.last_t = t - self.last_t, t
        xy, heading, moving = self._on_path()
        rate, target = 1.0, 0.0
        if moving:
            fwd = np.array([math.cos(heading), math.sin(heading)])
            left = np.array([-fwd[1], fwd[0]])
            rel = np.asarray(robot_xy) - (xy + self.offset * left)
            ahead, side = float(rel @ fwd), float(rel @ left)
            if 0.0 < ahead < self.LOOK_AHEAD and abs(side) < self.LOOK_SIDE:
                if self.side == 0.0:
                    self.side = -1.0 if side >= -0.1 else 1.0
                if ahead <= 0.4 and abs(side) >= 0.45:
                    rate = 0.5          # already next to each other: keep going, slowly
                elif ahead < self.STOP_AHEAD and abs(side) < self.STOP_SIDE:
                    rate = 0.0
            elif abs(self.offset) < 0.05:
                self.side = 0.0
            if self.waited >= self.PATIENCE:
                target = self.side * self.SIDESTEP
                if ahead < -0.8 or np.linalg.norm(rel) > self.LOOK_AHEAD + 1.0:
                    self.waited = 0.0
            elif rate > 0.0:
                self.waited = 0.0
        if rate == 0.0:
            self.waited += dt
        self.offset += float(np.clip(target - self.offset, -self.SIDE_SPEED * dt, self.SIDE_SPEED * dt))
        self.walk_time += rate * dt
        xy, self.heading, _ = self._on_path()
        self.xy = xy + self.offset * np.array([-math.sin(self.heading), math.cos(self.heading)])
        return self.xy


# ------------------------------------------------------------------ robot

def shape_command(vx, wz):
    """Turn a requested (vx, wz) into one the walking policy can follow.

    The policy tracks 0.5 to 1.5 m/s well, but falls when it is asked to creep or to turn on the spot, so slow
    commands are sped up to 0.5 m/s and turns are walked as an arc.
    """
    if abs(vx) < 0.03:
        vx = 0.0
    if abs(wz) < 0.05:
        wz = 0.0
    if vx == 0.0 and wz == 0.0:
        return 0.0, 0.0
    if vx < 0.05:
        return 0.5, math.copysign(0.7, wz) if wz else 0.0
    return min(max(vx, 0.5), 1.5), min(max(wz, -0.8), 0.8)


class CommandWatchdog:
    """Holds the latest /cmd_vel and returns zero once it is too old.

    It has to be too old in both wall-clock and simulated time. When recording in 1080p one loop step can take
    half a second of wall-clock time, and checking only that kept stopping the robot.
    """

    def __init__(self, timeout=0.5):
        self.timeout = timeout
        self.cmd = (0.0, 0.0)
        self.wall = self.sim = -math.inf

    def receive(self, vx, wz, wall, sim):
        self.cmd, self.wall, self.sim = (vx, wz), wall, sim

    def read(self, wall, sim):
        if wall - self.wall > self.timeout and sim - self.sim > self.timeout:
            return 0.0, 0.0
        return self.cmd


# ------------------------------------------------------------------ camera

class ChaseCamera:
    """Smoothed follow camera behind and above the robot, pulled in when a wall or tree is in the way."""

    DISTANCE, HEIGHT = 3.4, 1.9
    LOOK_AHEAD, LOOK_HEIGHT = 2.0, 0.3
    PIVOT_HEIGHT = 1.0              # rays to the camera start this far above the ground at the robot
    CLEARANCE, CLOSEST = 0.4, 0.3   # m in front of an obstacle; closest position as a fraction of the way out

    def __init__(self):
        self.focus = None
        self.heading = self.ground = 0.0
        self.pull = 1.0

    def update(self, xy, yaw, ground, dt, raycast):
        """raycast(origin, direction, length) returns the distance to the first hit, or None.
        Returns the camera position and the point it looks at."""
        if self.focus is None:
            self.focus, self.heading, self.ground = np.array(xy, dtype=float), yaw, ground
        a = 1.0 - math.exp(-dt / 0.25)
        self.focus += a * (np.asarray(xy) - self.focus)
        self.ground += a * (ground - self.ground)
        turn = (yaw - self.heading + math.pi) % (2 * math.pi) - math.pi
        self.heading += (1.0 - math.exp(-dt / 0.8)) * turn

        fwd = np.array([math.cos(self.heading), math.sin(self.heading)])
        eye = np.array([*(self.focus - self.DISTANCE * fwd), self.ground + self.HEIGHT])
        target = np.array([*(self.focus + self.LOOK_AHEAD * fwd), self.ground + self.LOOK_HEIGHT])

        pivot = np.array([*self.focus, self.ground + self.PIVOT_HEIGHT])
        span = np.linalg.norm(eye - pivot)
        hit = raycast(pivot, (eye - pivot) / span, span)
        want = 1.0 if hit is None else float(np.clip((hit - self.CLEARANCE) / span, self.CLOSEST, 1.0))
        if want < self.pull:
            self.pull = want
        else:
            self.pull += (1.0 - math.exp(-dt / 0.6)) * (want - self.pull)
        return pivot + (eye - pivot) * self.pull, target


# ------------------------------------------------------------------ metrics

class Metrics:
    """Keeps track of how the episode went. `result` is what ends up in metrics.json."""

    def __init__(self, sc, sidewalk):
        self.goal = np.asarray(sc["goal"])
        self.timeout = sc["timeout_s"]
        self.sidewalk = sidewalk
        self.clutter = np.array([c for item in sc["clutter"]["items"] for c in item["circles"]]).reshape(-1, 3)
        self.last_xy = None
        self.on_sidewalk_m = 0.0
        self.in_contact = set()
        self.on_clutter = False
        self.result = {"scenario": sc["name"], "seed": sc["seed"], "end": None, "time_s": 0.0, "distance_m": 0.0,
                       "goal_dist_m": None, "person_contacts": 0, "closest_person_m": math.inf,
                       "clutter_contacts": 0, "closest_clutter_m": math.inf, "on_sidewalk": 1.0}

    def update(self, t, xy, people):
        """Add one time step. Returns "success" or "timeout" when the episode is over, else None."""
        r = self.result
        xy = np.array(xy)
        if self.last_xy is not None:
            step = float(np.linalg.norm(xy - self.last_xy))
            r["distance_m"] += step
            self.on_sidewalk_m += step * self.sidewalk.is_walkable(xy)
            r["on_sidewalk"] = self.on_sidewalk_m / max(r["distance_m"], 1e-9)
        self.last_xy = xy

        for i, p in enumerate(people):
            dist = float(np.linalg.norm(p - xy))
            r["closest_person_m"] = min(r["closest_person_m"], dist)
            if dist >= CONTACT_DIST:
                self.in_contact.discard(i)
            elif i not in self.in_contact:
                self.in_contact.add(i)
                r["person_contacts"] += 1
        if len(self.clutter):
            dist = float((np.linalg.norm(self.clutter[:, :2] - xy, axis=1) - self.clutter[:, 2]).min())
            r["closest_clutter_m"] = min(r["closest_clutter_m"], dist)
            r["clutter_contacts"] += dist < FOOT_REACH and not self.on_clutter
            self.on_clutter = dist < FOOT_REACH

        r["time_s"] = t
        r["goal_dist_m"] = float(np.linalg.norm(self.goal - xy))
        if r["goal_dist_m"] <= 1.0:
            return "success"
        return "timeout" if t >= self.timeout else None

    def save(self, path, end):
        self.result["end"] = end
        out = {k: round(v, 3) if isinstance(v, float) and math.isfinite(v) else v for k, v in self.result.items()}
        out = {k: None if v == math.inf else v for k, v in out.items()}
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        return out
