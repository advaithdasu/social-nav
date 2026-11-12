"""Isaac-free pieces of the sim runner (unit-tested in sim/tests/test_sim_core.py).

* scenario loading / CLI overrides, splat scene config
* scripted pedestrian kinematics (polyline paths, loop / ping-pong / once)
* episode metrics: success (1 m and 3 m), collisions, min pedestrian distance,
  time-to-goal, falls, path length, region use (walkable vs off-path, sim/regions.py)
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- chase camera

def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class ChaseRig:
    """Smoothed third-person follow camera.

    A raw "stay 4 m behind the base yaw" camera jitters with every gait step and whips around when
    the robot turns in place. Here the focus point and heading are low-passed (exponential, time
    constants tau_pos_s / tau_yaw_s), the camera sits behind and above the smoothed focus, and it
    looks slightly ahead of the robot so the path it is about to walk stays in frame.
    """

    def __init__(self, cfg: dict):
        self.distance = float(cfg["distance"])
        self.elevation = float(cfg["elevation"])
        self.look_ahead = float(cfg["look_ahead"])
        self.target_z = float(cfg["target_z"])
        self.tau_pos = float(cfg["tau_pos_s"])
        self.tau_yaw = float(cfg["tau_yaw_s"])
        self.focus: np.ndarray | None = None
        self.heading = 0.0
        self.ground_z = 0.0

    @staticmethod
    def _alpha(dt: float, tau: float) -> float:
        return 1.0 if tau <= 0 else 1.0 - math.exp(-max(dt, 0.0) / tau)

    def update(self, pos_xy, yaw: float, dt: float, ground_z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Advance the smoothing by dt (sim seconds); returns (eye, target) in world coordinates.
        elevation and target_z are heights above the ground under the robot (ground_z, smoothed like
        the focus), so the camera follows scenes whose ground isn't at z = 0."""
        pos_xy = np.asarray(pos_xy, dtype=float)[:2]
        if self.focus is None:
            self.focus, self.heading, self.ground_z = pos_xy.copy(), float(yaw), float(ground_z)
        else:
            a = self._alpha(dt, self.tau_pos)
            self.focus += a * (pos_xy - self.focus)
            self.ground_z += a * (float(ground_z) - self.ground_z)
            self.heading = _wrap_pi(self.heading + self._alpha(dt, self.tau_yaw) * _wrap_pi(yaw - self.heading))
        fwd = np.array([math.cos(self.heading), math.sin(self.heading)])
        eye = np.array([*(self.focus - fwd * self.distance), self.ground_z + self.elevation])
        target = np.array([*(self.focus + fwd * self.look_ahead), self.ground_z + self.target_z])
        return eye, target


# ----------------------------------------------------------------------------- scenario

DEFAULT_SCENARIO = {
    "name": "unnamed",
    "seed": 0,
    # type "ground": a bare flat floor (locomotion tests); type "splat": a Gaussian-splat scene, see SPLAT_DEFAULTS
    "scene": {"type": "ground", "size": 80.0, "sky": None},
    "robot": {"start": [0.0, 0.0, 0.0]},           # x, y, yaw (rad)
    "goal": [10.0, 0.0],
    "timeout_s": 120.0,
    "success_radius": 1.0,
    "success_radius_loose": 3.0,
    "max_falls": 3,
    "collision_radius": 0.35,                      # robot footprint radius for collision checks
    "pedestrian_radius": 0.25,
    "obstacles": [],
    "pedestrians": [],
    "pedestrian_yield": {},                        # walking pedestrians step aside for the robot, see YieldParams
    "terrain_blocks": [],                          # raised collision boxes (--curb-probe); see ground_height
    "regions": None,                               # top-down region labels for metrics, see sim/regions.py
    "camera": {"hfov_deg": 90.0, "width": 640, "height": 480,
               "mount": [0.28, 0.0, 0.45], "pitch_deg": 5.0, "rate_hz": 10.0},
    # Third-person follow camera (recordings + /chase/image_raw). Smoothed so gait wobble and
    # in-place turns do not shake the picture; see ChaseRig.
    "chase_camera": {"width": 960, "height": 540, "rate_hz": 10.0, "focal_mm": 18.0,
                     "distance": 3.2, "elevation": 1.7, "look_ahead": 1.5, "target_z": 0.25,
                     "tau_pos_s": 0.25, "tau_yaw_s": 0.8},
}


# A 3D Gaussian splat exported by 3DGRUT / NuRec as USDZ (rendered by Isaac Sim's RTX renderer) plus
# what physics needs, since the splat itself has no collision. docs/SPLATS.md has the workflow.
SPLAT_DEFAULTS = {
    "usdz": None,               # path to the splat USDZ; relative paths are resolved against $WORK
    "prim_path": None,          # prim inside the USDZ to reference (default: its defaultPrim)
    # splat file -> world (z up, metres, walkable ground at ground_z). Applied as scale, then
    # rotate X, Y, Z (degrees, about world axes), then translate.
    "transform": {"translate": [0.0, 0.0, 0.0], "rotate_xyz_deg": [0.0, 0.0, 0.0], "scale": 1.0},
    "collider": None,           # optional USD mesh of the ground/curbs/walls (e.g. from nvblox or a mesh export)
    "collider_transform": None, # default: same as `transform`
    "ground_plane": True,       # invisible flat collision plane at ground_z (under the collider, or instead of it)
    "ground_z": 0.0,
    "ground_size": 400.0,
    "ray_top": 3.0,             # ground lookups ray-cast the collider from ground_z + ray_top downwards
    "sky": None,                # NVIDIA sky HDR (e.g. "Cloudy/abandoned_parking_4k.hdr"); None = plain dome
    "sky_intensity": 1000.0,    # dome + sun light only the robot, people and props; the splat carries its own lighting
    "sun_intensity": 2000.0,
}


def resolve_path(p: str | None) -> str | None:
    """Absolute paths and URLs as given; relative ones against $WORK (else the repo root)."""
    if not p or "://" in p or os.path.isabs(p):
        return p
    root = os.environ.get("WORK") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, p)


def normalize_transform(t: dict | None) -> dict:
    t = dict(t or {})
    s = t.get("scale", 1.0)
    scale = [float(s)] * 3 if isinstance(s, (int, float)) else [float(v) for v in s]
    out = {"translate": [float(v) for v in t.get("translate", [0.0, 0.0, 0.0])],
           "rotate_xyz_deg": [float(v) for v in t.get("rotate_xyz_deg", [0.0, 0.0, 0.0])],
           "scale": scale}
    if len(out["translate"]) != 3 or len(out["rotate_xyz_deg"]) != 3 or len(scale) != 3:
        raise ValueError(f"transform needs 3-vectors (scale may be one number): {t}")
    return out


def transform_matrix(t: dict) -> np.ndarray:
    """4x4 matrix (column vectors) of a normalized transform: translate @ Rz @ Ry @ Rx @ scale.
    Same convention as the USD ops go2_sim.py authors (translate, rotateXYZ, scale)."""
    rx, ry, rz = (math.radians(a) for a in t["rotate_xyz_deg"])
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Rz @ Ry @ Rx @ np.diag(t["scale"])
    m[:3, 3] = t["translate"]
    return m


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_scenario(path: str | None, overrides: dict | None = None) -> dict:
    data = {}
    if path:
        with open(path) as fh:
            text = fh.read()
        if path.endswith((".yaml", ".yml")):
            import yaml  # available in Isaac Sim's python and the ROS env

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
    sc = deep_update(DEFAULT_SCENARIO, data)
    sc = deep_update(sc, overrides or {})
    apply_seed(sc)
    kind = sc["scene"].get("type")
    if kind == "splat":
        scene = deep_update(SPLAT_DEFAULTS, sc["scene"])
        if not scene["usdz"]:
            raise ValueError(f"scene.type splat needs scene.usdz ({path})")
        scene["usdz"] = resolve_path(scene["usdz"])
        scene["collider"] = resolve_path(scene["collider"])
        scene["transform"] = normalize_transform(scene["transform"])
        scene["collider_transform"] = (normalize_transform(scene["collider_transform"])
                                       if scene["collider_transform"] else scene["transform"])
        sc["scene"] = scene
    elif kind != "ground":
        raise ValueError(f"unknown scene.type {kind!r} (ground | splat)")
    if sc.get("regions"):
        from regions import RegionMap  # same directory (sim/); fails early on a malformed block

        if sc["regions"].get("grid"):
            sc["regions"]["grid"] = resolve_path(sc["regions"]["grid"])
        RegionMap(sc["regions"])
    return sc


# ----------------------------------------------------------------------------- terrain

def ground_height(blocks, xy) -> float:
    """Height of the walkable ground at xy: the highest raised terrain block containing it, else 0.
    blocks: [{"x0", "y0", "x1", "y1", "h"}] (axis-aligned boxes standing on z = 0)."""
    x, y = float(xy[0]), float(xy[1])
    return max((float(b["h"]) for b in blocks or [] if b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"]),
               default=0.0)


def curb_probe_layout(heights, speeds, approach_deg=(0.0, 30.0), spacing: float = 9.0,
                      run_up: float = 2.0, depth: float = 4.0, width: float = 6.0):
    """Step-climbing test course for go2_sim.py --curb-probe: one platform per height in a row
    along x (centred on x = 0), each `depth` m deep (y) and `width` m wide. Trials walk at a constant commanded speed
    from `run_up` m before a platform's near edge (y = 0), up, across and down its far edge.
    approach_deg = angle between the walking direction and the curb normal (0 = square on).
    Returns (terrain blocks, trials)."""
    blocks, trials = [], []
    for i, h in enumerate(heights):
        cx = (i - (len(heights) - 1) / 2) * spacing   # row centred on x = 0
        blocks.append({"x0": cx - width / 2, "y0": 0.0, "x1": cx + width / 2, "y1": depth, "h": float(h)})
        for ang in approach_deg:
            a = math.radians(float(ang))
            yaw = math.pi / 2 - a                         # +y rotated towards +x
            sx = cx - run_up * math.tan(a)                # aim at the platform's centre line
            for v in speeds:
                trials.append({"h": float(h), "speed": float(v), "approach_deg": float(ang),
                               "start": [sx, -run_up, yaw], "y_up": 0.0, "y_down": depth})
    return blocks, trials


class RouteTracker:
    """Coarse route (like GPS turn points): the published goal is the next unreached waypoint,
    advancing once the robot is within `radius` of it; the scenario goal is the last waypoint."""

    def __init__(self, route, goal, radius: float = 2.0):
        self.points = [np.asarray(p, dtype=np.float64)[:2] for p in (route or [])] + [np.asarray(goal, np.float64)[:2]]
        self.radius = float(radius)
        self.idx = 0

    @property
    def target(self) -> np.ndarray:
        return self.points[self.idx]

    def update(self, xy) -> bool:
        """Returns True when the target changed."""
        changed = False
        while self.idx < len(self.points) - 1 and np.linalg.norm(np.asarray(xy)[:2] - self.points[self.idx]) < self.radius:
            self.idx += 1
            changed = True
        return changed


class RouteCarrot:
    """A goal `lookahead` metres ahead of the robot along the route polyline (start, route points, goal).

    With route points ~10 m apart, a robot 1.5 m off the line sees its waypoint only ~9 degrees off until it
    is nearly there, so nothing pulls it back toward the line in between. A carrot a few metres ahead turns
    the same offset into ~20 degrees. Progress along the line only moves forward and is searched within
    `window` metres of the last projection, so a route that doubles back can't make the carrot jump."""

    def __init__(self, start, route, goal, lookahead: float = 4.0, window: float = 8.0):
        pts = [np.asarray(p, dtype=np.float64)[:2] for p in [start, *(route or []), goal]]
        keep = [pts[0]]
        for p in pts[1:]:
            if np.linalg.norm(p - keep[-1]) > 1e-6:
                keep.append(p)
        self.pts = np.array(keep)
        if len(self.pts) < 2:
            self.pts = np.vstack([self.pts, self.pts])
        seg = np.diff(self.pts, axis=0)
        self.seglen = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.total = float(self.cum[-1])
        self.lookahead = float(lookahead)
        self.window = float(window)
        self.s = 0.0

    def point_at(self, s: float) -> np.ndarray:
        s = min(max(float(s), 0.0), self.total)
        k = int(min(np.searchsorted(self.cum, s, side="right") - 1, len(self.seglen) - 1))
        if self.seglen[k] <= 0:
            return self.pts[k + 1].copy()
        return self.pts[k] + (s - self.cum[k]) / self.seglen[k] * (self.pts[k + 1] - self.pts[k])

    def project(self, xy) -> float:
        """Arc length of the nearest point on the route within [s - 2, s + window]."""
        p = np.asarray(xy, dtype=np.float64)[:2]
        lo, hi = self.s - 2.0, self.s + self.window
        best, best_s = math.inf, self.s
        for k in range(len(self.seglen)):
            if self.cum[k + 1] < lo or self.cum[k] > hi or self.seglen[k] <= 0:
                continue
            a, b = self.pts[k], self.pts[k + 1]
            t = float(np.clip(np.dot(p - a, b - a) / self.seglen[k] ** 2, 0.0, 1.0))
            s = float(np.clip(self.cum[k] + t * self.seglen[k], lo, hi))
            d = float(np.linalg.norm(p - self.point_at(s)))
            if d < best:
                best, best_s = d, s
        return best_s

    def update(self, xy) -> np.ndarray:
        """Advance progress to the robot's position and return the carrot."""
        self.s = max(self.s, self.project(xy))
        return self.point_at(self.s + self.lookahead)


# ----------------------------------------------------------------------------- Go2 locomotion policy I/O

# Isaac Lab Isaac-Velocity-Flat-Unitree-Go2-v0 (UNITREE_GO2_CFG): joint order of the policy (= PhysX DOF order),
# default pose, action scale 0.25, DC motor Kp 25 / Kd 0.5 / 23.5 N*m, 200 Hz physics, decimation 4.
GO2_JOINTS = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
              "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
              "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"]
GO2_DEFAULT_Q = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], dtype=np.float32)
GO2_ACTION_SCALE = 0.25
GO2_KP, GO2_KD, GO2_MAX_EFFORT = 25.0, 0.5, 23.5


def rot_from_xyzw(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def go2_observation(quat_xyzw, lin_w, ang_w, command, q, qd, last_action) -> np.ndarray:
    """48-D Isaac Lab velocity-task observation: base lin vel (body), base ang vel (body), projected
    gravity, command [vx, vy, wz], joint pos - default, joint vel, last action. No scaling."""
    R = rot_from_xyzw(quat_xyzw)
    return np.concatenate([R.T @ np.asarray(lin_w, np.float64), R.T @ np.asarray(ang_w, np.float64),
                           R.T @ np.array([0.0, 0.0, -1.0]), np.asarray(command, np.float64),
                           np.asarray(q, np.float64) - GO2_DEFAULT_Q, np.asarray(qd, np.float64),
                           np.asarray(last_action, np.float64)]).astype(np.float32)


# Isaac-Velocity-Rough-Unitree-Go2-v0 appends a 187-D height scan (17 x 11 rays, 0.1 m grid) to the
# 48-D observation. In the released checkpoint those 187 first-layer weight columns are still at
# their random initialisation (std 0.038 vs 0.038 for torch's default init, no correlation between
# neighbouring rays, no drift shared with the bias): the scan carried no signal in training, so
# the network is a blind rough-terrain walker and is fed zeros there. DECISIONS #30. (Feeding the
# flat-ground value, about -0.18 per ray, instead was measured and changes nothing: DECISIONS #32.)
GO2_SCAN_DIM = 187


def go2_policy_input(obs48: np.ndarray, policy: str) -> np.ndarray:
    if policy == "rough":
        return np.concatenate([obs48, np.zeros(GO2_SCAN_DIM, dtype=np.float32)])
    return obs48


def apply_seed(sc: dict) -> None:
    """Seeded jitter of pedestrian timing/speed so seeds give different (reproducible) runs."""
    rng = np.random.default_rng(int(sc.get("seed", 0)))
    for p in sc.get("pedestrians", []):
        jit = p.get("jitter", {"speed": 0.1, "delay": 1.0})
        p["_speed"] = float(p.get("speed", 1.2)) * (1.0 + rng.uniform(-1, 1) * jit.get("speed", 0.0))
        p["_delay"] = max(0.0, float(p.get("start_delay", 0.0)) + rng.uniform(0, 1) * jit.get("delay", 0.0))


# ----------------------------------------------------------------------------- pedestrians

class PedestrianPath:
    """Constant-speed motion along a polyline. mode: loop | pingpong | once."""

    def __init__(self, points, speed: float, mode: str = "pingpong", start_delay: float = 0.0):
        self.pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(self.pts) < 2:
            raise ValueError("pedestrian path needs >= 2 points")
        if mode == "loop":
            self.pts = np.vstack([self.pts, self.pts[:1]])
        self.mode = mode
        self.speed = max(1e-3, float(speed))
        self.delay = float(start_delay)
        seg = np.diff(self.pts, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])

    def _at_s(self, s: float) -> tuple[np.ndarray, float]:
        s = min(max(s, 0.0), self.length)
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        frac = 0.0 if self.seg_len[i] == 0 else (s - self.cum[i]) / self.seg_len[i]
        p = self.pts[i] + frac * (self.pts[i + 1] - self.pts[i])
        d = self.pts[i + 1] - self.pts[i]
        return p, math.atan2(d[1], d[0])

    def state(self, t: float) -> tuple[np.ndarray, float, bool]:
        """position (2,), heading (rad), moving?"""
        tt = t - self.delay
        if tt <= 0:
            p, h = self._at_s(0.0)
            return p, h, False
        s = tt * self.speed
        if self.mode == "loop":
            p, h = self._at_s(s % self.length)
            return p, h, True
        if self.mode == "pingpong":
            period = 2 * self.length
            s = s % period
            if s <= self.length:
                p, h = self._at_s(s)
                return p, h, True
            p, h = self._at_s(period - s)
            return p, h + math.pi, True
        # once
        p, h = self._at_s(s)
        return p, h, s < self.length


@dataclass
class YieldParams:
    """How a walking pedestrian reacts to the robot (scenario `pedestrian_yield`)."""
    enabled: bool = True
    lookahead_m: float = 4.0     # react to the robot when it is this far ahead or closer ...
    corridor_m: float = 1.2      # ... and within this lateral distance of the pedestrian's line
    offset_m: float = 0.7        # sidestep distance from the scripted path
    lateral_speed: float = 0.5   # m/s, how fast the sidestep builds up and decays
    slow_m: float = 2.0          # robot closer than this ahead: half speed
    stop_m: float = 1.0          # closer than this ahead and less than pass_clear_m to the side: stop and wait
    pass_clear_m: float = 0.6    # lateral clearance (robot + person radius) at which it walks past


class ReactiveWalker:
    """A scripted PedestrianPath that yields to the robot: when the robot is ahead in its corridor
    it steps aside (to the side away from the robot, its own right if the robot is dead ahead),
    slows down and stops when the robot is very close, then drifts back onto the path. Progress
    along the path is integrated, so stopping delays the rest of the walk. With params.enabled
    False (or a pedestrian that never moves) it is the plain PedestrianPath.

    SidewalkBench steers its walking pedestrians around the robot with RVO2; this keeps ours on
    their scripted route instead of solving for collision-free velocities."""

    def __init__(self, path: PedestrianPath, params: YieldParams | None = None):
        self.path = path
        self.p = params or YieldParams()
        self.t_virtual: float | None = None   # path time (PedestrianPath.state argument)
        self.t_last: float | None = None
        self.offset = 0.0                     # lateral offset, + = pedestrian's left
        self.side = 0.0
        self.state = path.state(0.0)

    def step(self, t: float, robot_xy=None) -> tuple[np.ndarray, float, bool]:
        """Advance to episode time t; returns (position, heading, moving)."""
        dt = 0.0 if self.t_last is None else max(0.0, t - self.t_last)
        self.t_last = t
        if self.t_virtual is None:
            self.t_virtual = t
        p0, h, moving = self.path.state(self.t_virtual)
        rate, target = 1.0, 0.0
        if self.p.enabled and moving and robot_xy is not None:
            fwd = np.array([math.cos(h), math.sin(h)])
            left = np.array([-fwd[1], fwd[0]])
            here = p0 + self.offset * left
            rel = np.asarray(robot_xy, dtype=np.float64)[:2] - here
            ahead, lat = float(rel @ fwd), float(rel @ left)
            if 0.0 < ahead < self.p.lookahead_m and abs(lat) < self.p.corridor_m:
                if self.side == 0.0:
                    self.side = -1.0 if lat >= -0.1 else 1.0    # step away from the robot, default to the right
                target = self.side * self.p.offset_m
                if ahead < self.p.stop_m and abs(lat) < self.p.pass_clear_m:
                    rate = 0.0
                elif ahead < self.p.slow_m:
                    rate = 0.5
            else:
                self.side = 0.0 if abs(self.offset) < 0.05 else self.side
        step = self.p.lateral_speed * dt
        self.offset += float(np.clip(target - self.offset, -step, step))
        self.t_virtual += rate * dt
        p0, h2, moving = self.path.state(self.t_virtual)
        if math.cos(h2 - h) < 0.0:   # turned around (ping-pong end): keep the same physical side
            self.offset, self.side = -self.offset, -self.side
        h = h2
        left = np.array([-math.sin(h), math.cos(h)])
        self.state = (p0 + self.offset * left, h, moving and rate > 0.0)
        return self.state


# ----------------------------------------------------------------------------- geometry

def dist_point_to_box(p: np.ndarray, center: np.ndarray, half: np.ndarray, yaw: float) -> float:
    """2D distance from point to an oriented rectangle (0 if inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    q = np.abs(local) - np.asarray(half, dtype=np.float64)
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(max(q[0], q[1]), 0.0))


def obstacle_distance(p: np.ndarray, ob: dict) -> float:
    if ob.get("type", "box") in ("cylinder", "usd"):
        return float(np.linalg.norm(np.asarray(p) - np.asarray(ob["pos"][:2]))) - float(ob["radius"])
    half = np.asarray(ob["size"][:2], dtype=np.float64) / 2.0
    return dist_point_to_box(p, ob["pos"][:2], half, float(ob.get("yaw", 0.0)))


def is_fallen(base_z: float, up_z: float, min_z: float = 0.08, min_up: float = 0.5) -> bool:
    """up_z = z-component of the base's up axis in world (1 = upright).

    The flat-terrain policy walks at ~0.25 m (0.30 m standing); the bundled one walks crouched at
    ~0.13-0.16 m. Height alone therefore only flags a base lying on the ground.
    """
    return base_z < min_z or up_z < min_up


# ----------------------------------------------------------------------------- command shaping

@dataclass
class GaitShaperParams:
    v_walk_min: float = 0.45      # slowest forward speed the policy tracks reliably (diag: 0.45 -> 0.40)
    v_max: float = 1.0            # policy training range |vx| <= 1
    wz_max: float = 1.0           # policy training range |wz| <= 1
    wz_inplace: float = 1.0       # yaw rate used for "turn in place" requests
    inplace_turn_vx: float = 0.45 # ...executed as a tight walking arc: pure rotation is out of the policy's
                                  # training distribution (vx, vy, wz sampled jointly) and barely turns
    vx_inplace_below: float = 0.05
    deadband_v: float = 0.03
    deadband_wz: float = 0.05
    start_pulse_s: float = 0.5    # gait-start pulse when leaving standstill
    start_pulse_vx: float = 0.5
    start_pulse_wz: float = 0.5
    stuck_s: float = 1.5          # commanded motion but no motion for this long -> re-init policy runtime
    stuck_speed: float = 0.05


class GaitShaper:
    """Locomotion-layer adapter between /cmd_vel (desired body velocity) and the bundled
    Go2 flat-terrain policy, which (measured with go2_sim.py --diag, docs/DECISIONS.md):

      * tracks forward speeds >= 0.45 m/s and walking turns well;
      * fails to start a gait from standstill for slow (< ~0.3 m/s) or yaw-only commands, and
        after a slow command can enter a stuck crouch that persists for any command until the
        policy runtime is re-initialised (runner.initialize(), no teleport);
      * barely turns in place (pure rotation is out of its training distribution), while
        walking turns track well (0.5 m/s + 0.6 rad/s -> 0.45 m/s, 0.54 rad/s).

    So: deadband -> stand; leaving standstill -> short forward gait-start pulse; forward
    commands floored at v_walk_min; yaw-only commands -> walking arc (inplace_turn_vx,
    +-wz_inplace, ~0.45 m radius); stuck detection requests a policy re-init.
    Returns (command, reinit_requested).
    """

    def __init__(self, params: GaitShaperParams | None = None):
        self.p = params or GaitShaperParams()
        self.moving = False
        self.pulse_until: float | None = None
        self.stuck_since: float | None = None
        self.n_reinit = 0
        self.n_pulses = 0

    def reset(self) -> None:
        self.moving = False
        self.pulse_until = None
        self.stuck_since = None

    @staticmethod
    def _clamp(v: float, m: float) -> float:
        return max(-m, min(m, v))

    def shape(self, t: float, desired, measured=(0.0, 0.0)) -> tuple[tuple[float, float, float], bool]:
        p = self.p
        vx, vy, wz = (float(x) for x in desired)
        vx = 0.0 if abs(vx) < p.deadband_v else vx
        vy = 0.0 if abs(vy) < p.deadband_v else vy
        wz = 0.0 if abs(wz) < p.deadband_wz else wz
        if vx == 0.0 and vy == 0.0 and wz == 0.0:
            self.reset()
            return (0.0, 0.0, 0.0), False
        reinit = False
        if not self.moving:
            self.moving = True
            self._start_pulse(t)
        elif self.pulse_until is None or t >= self.pulse_until:
            m_v, m_wz = abs(float(measured[0])), abs(float(measured[1]))
            if m_v < p.stuck_speed and m_wz < p.stuck_speed:
                self.stuck_since = t if self.stuck_since is None else self.stuck_since
                if t - self.stuck_since > p.stuck_s:
                    reinit = True
                    self.n_reinit += 1
                    self.stuck_since = None
                    self._start_pulse(t)
            else:
                self.stuck_since = None
        if self.pulse_until is not None and t < self.pulse_until:
            w = math.copysign(p.start_pulse_wz, wz) if wz != 0.0 else 0.0
            return (p.start_pulse_vx if vx >= 0 else -p.start_pulse_vx, 0.0, w), reinit
        if abs(vx) < p.vx_inplace_below and vy == 0.0:
            return (p.inplace_turn_vx, 0.0, math.copysign(p.wz_inplace, wz) if wz != 0.0 else 0.0), reinit
        if vx != 0.0:
            vx = math.copysign(max(abs(vx), p.v_walk_min), vx)
        return (self._clamp(vx, p.v_max), vy, self._clamp(wz, p.wz_max)), reinit

    def _start_pulse(self, t: float) -> None:
        self.pulse_until = t + self.p.start_pulse_s
        self.stuck_since = None
        self.n_pulses += 1


# ----------------------------------------------------------------------------- metrics

@dataclass
class EpisodeMetrics:
    scenario: str
    seed: int
    goal: list
    start: list
    success: bool = False                 # within success_radius (1 m)
    success_loose: bool = False           # within 3 m and < 3 collisions (SocNav-style)
    time_to_goal_s: float | None = None
    final_goal_dist_m: float = math.inf
    min_goal_dist_m: float = math.inf
    collisions_obstacle: int = 0
    collisions_pedestrian: int = 0
    min_ped_dist_m: float = math.inf
    min_obstacle_dist_m: float = math.inf
    falls: int = 0
    path_length_m: float = 0.0
    sim_time_s: float = 0.0
    wall_time_s: float = 0.0
    end_reason: str = "running"
    mean_inference_latency_ms: float | None = None
    inference_count: int = 0
    # region use (scenes with `regions`, else None); per-kind distances are in extra["region_m"]
    walkable_frac: float | None = None    # distance on walkable regions / path length
    offpath_m: float | None = None        # distance on everything else
    offpath_entries: int | None = None    # left the walkable regions for >= 0.5 m
    extra: dict = field(default_factory=dict)

    @property
    def collisions(self) -> int:
        return self.collisions_obstacle + self.collisions_pedestrian

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["collisions"] = self.collisions
        for k, v in list(d.items()):
            if isinstance(v, float) and math.isinf(v):
                d[k] = None
        return d


class MetricsTracker:
    def __init__(self, sc: dict):
        self.sc = sc
        self.goal = np.asarray(sc["goal"], dtype=np.float64)
        self.m = EpisodeMetrics(scenario=sc["name"], seed=int(sc.get("seed", 0)),
                                goal=list(map(float, sc["goal"])), start=list(map(float, sc["robot"]["start"])))
        self._last_xy = None
        self._in_ped_contact: dict[int, bool] = {}
        self._in_ob_contact: dict[int, bool] = {}
        self._latencies: list[float] = []
        self._inside_since: float | None = None
        self.obstacles = list(sc.get("obstacles", []))
        self.regions = None
        if sc.get("regions"):
            from regions import RegionMap

            self.regions = RegionMap(sc["regions"])
            self.region_m: dict[str, float] = {}
            self._off_run_m = 0.0          # current stretch off the walkable regions
            self._off_counted = False
            m = self.m
            m.walkable_frac, m.offpath_m, m.offpath_entries = 1.0, 0.0, 0

    def add_latency(self, ms: float) -> None:
        self._latencies.append(float(ms))

    def _update_regions(self, xy: np.ndarray, step_m: float) -> None:
        m, walkable = self.m, self.regions.walkable
        kind = self.regions.kind_at(xy)
        self.region_m[kind] = self.region_m.get(kind, 0.0) + step_m
        total = sum(self.region_m.values())
        on = sum(v for k, v in self.region_m.items() if k in walkable)
        m.walkable_frac = on / total if total > 0 else 1.0
        m.offpath_m = total - on
        if kind in walkable:
            self._off_run_m, self._off_counted = 0.0, False
        else:
            self._off_run_m += step_m
            if self._off_run_m >= 0.5 and not self._off_counted:
                m.offpath_entries += 1
                self._off_counted = True
        m.extra["region_m"] = {k: round(v, 3) for k, v in self.region_m.items()}

    def update(self, t: float, xy: np.ndarray, peds_xy: list[np.ndarray]) -> None:
        sc, m = self.sc, self.m
        xy = np.asarray(xy, dtype=np.float64)
        if self._last_xy is not None:
            step = float(np.linalg.norm(xy - self._last_xy))
            m.path_length_m += step
            if self.regions is not None:
                self._update_regions(xy, step)
        self._last_xy = xy
        gd = float(np.linalg.norm(self.goal - xy))
        m.final_goal_dist_m = gd
        m.min_goal_dist_m = min(m.min_goal_dist_m, gd)
        m.sim_time_s = t
        if gd <= sc["success_radius"] and not m.success:
            m.success = True
            m.time_to_goal_s = t
        r = sc["collision_radius"]
        for i, pxy in enumerate(peds_xy):
            d = float(np.linalg.norm(np.asarray(pxy) - xy))
            m.min_ped_dist_m = min(m.min_ped_dist_m, d)
            contact = d < r + sc["pedestrian_radius"]
            if contact and not self._in_ped_contact.get(i, False):
                m.collisions_pedestrian += 1
            self._in_ped_contact[i] = contact
        for i, ob in enumerate(self.obstacles):
            d = obstacle_distance(xy, ob)
            m.min_obstacle_dist_m = min(m.min_obstacle_dist_m, d)
            contact = d < r
            if contact and not self._in_ob_contact.get(i, False):
                m.collisions_obstacle += 1
            self._in_ob_contact[i] = contact

    def add_fall(self) -> None:
        self.m.falls += 1

    def done(self) -> str | None:
        sc, m = self.sc, self.m
        if m.success:
            return "success"
        if m.sim_time_s >= sc["timeout_s"]:
            return "timeout"
        if m.falls > sc["max_falls"]:
            return "too_many_falls"
        return None

    def finalize(self, reason: str, wall_s: float) -> EpisodeMetrics:
        m = self.m
        m.end_reason = reason
        m.wall_time_s = wall_s
        m.success_loose = bool(m.min_goal_dist_m <= self.sc["success_radius_loose"] and m.collisions < 3)
        if self._latencies:
            m.mean_inference_latency_ms = float(np.mean(self._latencies))
            m.inference_count = len(self._latencies)
        return m


def write_metrics(m: EpisodeMetrics, out_dir: str, csv_path: str | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    d = m.to_dict()
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(d, fh, indent=2)
    if csv_path:
        cols = ["scenario", "seed", "success", "success_loose", "time_to_goal_s", "final_goal_dist_m",
                "min_goal_dist_m", "collisions", "collisions_obstacle", "collisions_pedestrian", "min_ped_dist_m",
                "min_obstacle_dist_m", "falls", "path_length_m", "sim_time_s", "wall_time_s", "end_reason",
                "mean_inference_latency_ms", "inference_count", "run_dir",
                "walkable_frac", "offpath_m", "offpath_entries"]
        d["run_dir"] = out_dir
        _upgrade_csv_header(csv_path, cols)
        new = not os.path.exists(csv_path)
        with open(csv_path, "a") as fh:
            if new:
                fh.write(",".join(cols) + "\n")
            fh.write(",".join("" if d.get(c) is None else str(d.get(c)) for c in cols) + "\n")


def _upgrade_csv_header(csv_path: str, cols: list[str]) -> str | None:
    """Older metrics.csv files have fewer columns (new ones are appended at the end): rewrite the
    header and pad old rows so every row matches it. A file with any other layout (e.g. the city
    columns paved_frac, grass_m, road_m) is renamed to <name>.<n>.bak so a fresh file starts;
    returns the backup path in that case."""
    if not os.path.exists(csv_path):
        return None
    with open(csv_path) as fh:
        lines = fh.read().splitlines()
    if not lines or lines[0].split(",") == cols:
        return None
    old = lines[0].split(",")
    if old != cols[:len(old)]:
        n = 1
        while os.path.exists(f"{csv_path}.{n}.bak"):
            n += 1
        os.rename(csv_path, f"{csv_path}.{n}.bak")
        return f"{csv_path}.{n}.bak"
    pad = "," * (len(cols) - len(old))
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for ln in lines[1:]:
            fh.write(ln + pad + "\n")
    return None
