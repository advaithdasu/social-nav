"""Conversions between the world, robot and SocialNav frames.

World (odom) and robot frames follow ROS: x forward, y left, in metres. SocialNav uses X right, Y forward, in steps
of `step_scale` metres.
"""

import math

import numpy as np


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def world_to_robot(points, xy, yaw):
    p = np.asarray(points, dtype=float).reshape(-1, 2) - np.asarray(xy, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], axis=1)


def robot_to_world(points, xy, yaw):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]], axis=1) + np.asarray(xy, dtype=float)


def robot_to_model(points, step_scale):
    p = np.asarray(points, dtype=float)
    return np.stack([-p[..., 1], p[..., 0]], axis=-1) / step_scale


def model_to_robot(points, step_scale):
    p = np.asarray(points, dtype=float)
    return np.stack([p[..., 1], -p[..., 0]], axis=-1) * step_scale
