"""Frame conventions between ROS (REP-103) and SocialNav. Pure numpy, unit-tested.

ROS ego frame (base_link):  x = forward, y = left,  metres.
SocialNav model frame:      X = right,   Y = forward, "step units" (metres / step_scale).

    model_X = -ros_y / s      ros_x =  model_Y * s
    model_Y =  ros_x / s      ros_y = -model_X * s

See docs/FRAMES.md.
"""

from __future__ import annotations

import math

import numpy as np


def ros_to_model(xy_ros: np.ndarray, step_scale: float) -> np.ndarray:
    xy = np.asarray(xy_ros, dtype=np.float64).reshape(-1, 2)
    return np.stack([-xy[:, 1], xy[:, 0]], axis=1) / step_scale


def model_to_ros(xy_model: np.ndarray, step_scale: float) -> np.ndarray:
    xy = np.asarray(xy_model, dtype=np.float64).reshape(-1, 2)
    return np.stack([xy[:, 1], -xy[:, 0]], axis=1) * step_scale


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    """(x, y, z, w)"""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def world_to_ego(points_xy: np.ndarray, pose_xy: np.ndarray, yaw: float) -> np.ndarray:
    """World (odom) points -> ego frame of a robot at pose_xy with heading yaw (ROS axes)."""
    p = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2) - np.asarray(pose_xy, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], axis=1)


def ego_to_world(points_xy: np.ndarray, pose_xy: np.ndarray, yaw: float) -> np.ndarray:
    p = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]], axis=1)
    return out + np.asarray(pose_xy, dtype=np.float64)


def clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v if n <= max_norm or n == 0.0 else v * (max_norm / n)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
