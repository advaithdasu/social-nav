import math

import numpy as np
import pytest

from socialnav_ros.frames import (clip_norm, ego_to_world, model_to_ros, quat_from_yaw, ros_to_model,
                                  world_to_ego, wrap_angle, yaw_from_quat)
from socialnav_ros.history import Frame, History


def test_ros_to_model_axes():
    # straight ahead in ROS (x fwd) is +Y in the model; ROS right (-y) is model +X
    np.testing.assert_allclose(ros_to_model([[2.0, 0.0]], 0.5), [[0.0, 4.0]])
    np.testing.assert_allclose(ros_to_model([[0.0, -1.0]], 0.5), [[2.0, 0.0]])  # 1 m to the right
    np.testing.assert_allclose(ros_to_model([[0.0, 1.0]], 1.0), [[-1.0, 0.0]])  # left -> -X


def test_roundtrip():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(20, 2))
    np.testing.assert_allclose(model_to_ros(ros_to_model(pts, 0.37), 0.37), pts, atol=1e-12)


def test_model_right_turn_maps_to_negative_ros_y():
    # waypoints curving to the model's right (+X) must curve to ROS right (-y)
    wp_model = np.array([[0.1, 1.0], [0.4, 2.0], [1.0, 2.8]])
    wp_ros = model_to_ros(wp_model, 1.0)
    assert np.all(wp_ros[:, 0] > 0)  # forward
    assert np.all(wp_ros[:, 1] < 0)  # right


def test_world_ego_roundtrip_and_heading():
    pose, yaw = np.array([3.0, -2.0]), math.radians(90)
    # a point 1 m in front of a robot facing +y world
    np.testing.assert_allclose(world_to_ego([[3.0, -1.0]], pose, yaw), [[1.0, 0.0]], atol=1e-12)
    pts = np.array([[1.0, 2.0], [-4.0, 0.5]])
    np.testing.assert_allclose(ego_to_world(world_to_ego(pts, pose, yaw), pose, yaw), pts, atol=1e-12)


def test_goal_90_right_in_model_frame():
    # robot at origin facing +x world, goal at (0, -5) world = 5 m to the right
    ego = world_to_ego([[0.0, -5.0]], np.zeros(2), 0.0)
    m = ros_to_model(ego, 0.5)[0]
    assert m[0] == pytest.approx(10.0) and abs(m[1]) < 1e-9


def test_quat_yaw():
    for yaw in (-3.0, -1.0, 0.0, 0.5, 2.9):
        assert yaw_from_quat(*quat_from_yaw(yaw)) == pytest.approx(yaw)
    assert wrap_angle(3 * math.pi) == pytest.approx(-math.pi) or wrap_angle(3 * math.pi) == pytest.approx(math.pi)


def test_clip_norm():
    np.testing.assert_allclose(clip_norm([30.0, 40.0], 10.0), [6.0, 8.0])
    np.testing.assert_allclose(clip_norm([1.0, 1.0], 10.0), [1.0, 1.0])


def _frames(h, ts):
    for t in ts:
        h.add(Frame(stamp=t, image=t, x=t, y=0.0, yaw=0.0))


def test_history_spacing():
    h = History(n=5, dt=1.0, min_store_dt=0.1)
    _frames(h, np.arange(0, 10.01, 0.2))
    sel = h.select()
    assert [round(f.stamp, 1) for f in sel] == [6.0, 7.0, 8.0, 9.0, 10.0]


def test_history_padding_when_short():
    h = History(n=5, dt=1.0)
    _frames(h, [0.0, 0.5, 1.0, 1.5])
    sel = [f.stamp for f in h.select()]
    assert sel[-1] == 1.5 and sel[0] == 0.0 and len(sel) == 5 and sel == sorted(sel)


def test_history_reset_on_time_jump():
    h = History(n=5, dt=1.0)
    _frames(h, [0, 1, 2, 3])
    h.add(Frame(stamp=0.5, image=None, x=0, y=0, yaw=0))
    assert len(h) == 1


def test_history_min_store_dt():
    h = History(n=5, dt=1.0, min_store_dt=0.2)
    assert h.add(Frame(0.0, None, 0, 0, 0))
    assert not h.add(Frame(0.1, None, 0, 0, 0))
    assert h.add(Frame(0.25, None, 0, 0, 0))
