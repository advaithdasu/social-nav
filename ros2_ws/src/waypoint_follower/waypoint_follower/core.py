"""Waypoints -> velocity command (pure Python, unit-tested).

Pure-pursuit-style tracking of a short waypoint chunk expressed in the robot's
*current* ego frame (x forward, y left, metres):

  * target = first waypoint at least `lookahead` away (else the last one)
  * heading error a = atan2(y, x)
  * wz = clamp(k_yaw * a, +-max_wz)
  * vx = max_vx * max(0, cos a) ** heading_slowdown_pow, reduced near the goal,
    and zero when |a| > stop_turn_angle (turn in place first)
  * everything clamped to the command envelope

With `goal_blend` = w > 0 the heading error is pulled toward the goal: a = a_wp + w * (a_goal - a_wp).
SocialNav mostly keeps walking the way the robot faces and barely uses its goal input, so on a sidewalk it
ends up following one edge; the blend, with a goal a few metres ahead on the route, brings it back.
`align_mode="pure"` turns the blend off too (SocialNav's waypoints only).

Plus an optional goal-alignment stage (see docs/SOCIALNAV_IO.md): the released
SocialNav checkpoints are only weakly goal-conditioned, so when the goal bearing
exceeds `align_enter` we rotate in place toward the goal until it is within
`align_exit`, then hand steering back to SocialNav's waypoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class FollowerParams:
    max_vx: float = 0.5           # m/s (policy trained on |vx| <= 1.0)
    min_vx: float = 0.0
    max_wz: float = 0.8           # rad/s (policy trained on |wz| <= 1.0)
    k_yaw: float = 1.5
    lookahead: float = 0.6        # m
    heading_slowdown_pow: float = 2.0
    stop_turn_angle: float = math.radians(60)
    goal_tolerance: float = 0.5   # m, stop inside this radius
    goal_slowdown_radius: float = 1.5
    align_mode: str = "align"     # "align" | "pure"
    align_enter: float = math.radians(35)
    align_exit: float = math.radians(15)
    align_wz: float = 0.6
    # SocialNav signals "slow down / stop" with a short predicted path (e.g. right in front of
    # an obstacle or person). Below stop_reach we hold; up to full_speed_reach speed scales with reach.
    stop_reach: float = 0.35      # m, reach of the last waypoint
    full_speed_reach: float = 0.8 # m
    # Share of the heading error taken from the goal bearing instead of SocialNav's path (0 = SocialNav only).
    goal_blend: float = 0.0


@dataclass
class Command:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    mode: str = "idle"


class WaypointFollowerCore:
    def __init__(self, params: FollowerParams | None = None):
        self.p = params or FollowerParams()
        self.aligning = False

    def reset(self) -> None:
        self.aligning = False

    def pick_target(self, wps_ego: np.ndarray) -> np.ndarray | None:
        wps = np.asarray(wps_ego, dtype=np.float64).reshape(-1, 2)
        if wps.size == 0:
            return None
        d = np.linalg.norm(wps, axis=1)
        idx = np.nonzero(d >= self.p.lookahead)[0]
        return wps[idx[0]] if idx.size else wps[-1]

    def compute(self, wps_ego: np.ndarray | None, goal_ego: np.ndarray | None) -> Command:
        p = self.p
        goal_dist = float(np.linalg.norm(goal_ego)) if goal_ego is not None else math.inf
        if goal_dist <= p.goal_tolerance:
            self.aligning = False
            return Command(mode="arrived")

        if goal_ego is not None and p.align_mode == "align":
            bearing = math.atan2(goal_ego[1], goal_ego[0])
            if self.aligning and abs(bearing) < p.align_exit:
                self.aligning = False
            elif not self.aligning and abs(bearing) > p.align_enter:
                self.aligning = True
            if self.aligning:
                return Command(wz=math.copysign(p.align_wz, bearing), mode="align")

        if wps_ego is None:
            return Command(mode="no_waypoints")
        target = self.pick_target(wps_ego)
        if target is None or float(np.linalg.norm(target)) < 1e-3:
            return Command(mode="hold")
        reach = float(np.linalg.norm(np.asarray(wps_ego, dtype=np.float64).reshape(-1, 2)[-1]))
        if reach < p.stop_reach:
            return Command(mode="model_stop")

        a = math.atan2(target[1], target[0])
        if goal_ego is not None and p.goal_blend > 0 and p.align_mode != "pure":
            a_goal = math.atan2(goal_ego[1], goal_ego[0])
            a += p.goal_blend * math.atan2(math.sin(a_goal - a), math.cos(a_goal - a))
        wz = max(-p.max_wz, min(p.max_wz, p.k_yaw * a))
        if abs(a) > p.stop_turn_angle:
            vx = 0.0
        else:
            vx = p.max_vx * max(0.0, math.cos(a)) ** p.heading_slowdown_pow
        vx *= min(1.0, reach / p.full_speed_reach)
        if goal_dist < p.goal_slowdown_radius:
            vx *= max(0.3, goal_dist / p.goal_slowdown_radius)
        vx = max(p.min_vx, min(p.max_vx, vx))
        return Command(vx=vx, wz=wz, mode="follow")


def clamp_command(cmd: Command, max_vx: float, max_vy: float, max_wz: float) -> Command:
    return Command(
        vx=max(-max_vx, min(max_vx, cmd.vx)),
        vy=max(-max_vy, min(max_vy, cmd.vy)),
        wz=max(-max_wz, min(max_wz, cmd.wz)),
        mode=cmd.mode,
    )
