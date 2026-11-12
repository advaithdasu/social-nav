import math

import numpy as np
import pytest

from waypoint_follower.core import Command, FollowerParams, WaypointFollowerCore, clamp_command

FAR_AHEAD = np.array([10.0, 0.0])


def core(**kw):
    return WaypointFollowerCore(FollowerParams(**kw))


def test_straight_ahead_goes_forward():
    c = core().compute(np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]]), FAR_AHEAD)
    assert c.mode == "follow" and c.vx > 0.4 and abs(c.wz) < 1e-6


def test_waypoints_curving_right_turn_right():
    c = core(align_mode="pure").compute(np.array([[0.5, -0.1], [1.0, -0.4], [1.4, -0.9]]), FAR_AHEAD)
    assert c.wz < 0 and c.vx > 0


def test_waypoints_curving_left_turn_left():
    c = core(align_mode="pure").compute(np.array([[0.5, 0.1], [1.0, 0.4], [1.4, 0.9]]), FAR_AHEAD)
    assert c.wz > 0


def test_large_heading_error_turns_in_place():
    c = core(align_mode="pure").compute(np.array([[0.0, 1.0], [-0.5, 1.5]]), FAR_AHEAD)
    assert c.vx == 0.0 and c.wz > 0


def test_bounded():
    p = FollowerParams(max_vx=0.5, max_wz=0.8, align_mode="pure")
    rng = np.random.default_rng(1)
    c = WaypointFollowerCore(p)
    for _ in range(500):
        wps = rng.normal(scale=3.0, size=(5, 2))
        cmd = c.compute(wps, rng.normal(scale=10, size=2))
        assert 0.0 <= cmd.vx <= 0.5 + 1e-9 and abs(cmd.wz) <= 0.8 + 1e-9


def test_arrived_stops():
    c = core().compute(np.array([[1.0, 0.0]]), np.array([0.3, 0.1]))
    assert c.mode == "arrived" and c.vx == 0 and c.wz == 0


def test_align_mode_rotates_toward_goal_then_hands_back():
    c = core(align_mode="align")
    wps_forward = np.array([[0.6, 0.0], [1.2, 0.0]])
    goal_right = np.array([0.0, -8.0])  # 90 deg right
    cmd = c.compute(wps_forward, goal_right)
    assert cmd.mode == "align" and cmd.wz < 0 and cmd.vx == 0
    # within exit threshold -> follow
    cmd = c.compute(wps_forward, np.array([8.0, -1.0]))  # ~7 deg
    assert cmd.mode == "follow"


def test_align_hysteresis():
    c = core(align_mode="align")
    c.compute(None, np.array([0.0, 8.0]))  # 90 deg left -> aligning
    cmd = c.compute(None, np.array([8.0, 8.0 * math.tan(math.radians(25))]))  # 25 deg: still > exit
    assert cmd.mode == "align"


def test_pure_mode_ignores_goal_bearing():
    cmd = core(align_mode="pure").compute(np.array([[0.6, 0.0], [1.2, 0.0]]), np.array([0.0, -8.0]))
    assert cmd.mode == "follow" and cmd.vx > 0


def test_short_prediction_means_stop():
    c = core(align_mode="pure").compute(np.array([[0.05, 0.0], [0.1, 0.0], [0.2, 0.0]]), FAR_AHEAD)
    assert c.mode == "model_stop" and c.vx == 0.0 and c.wz == 0.0


def test_speed_scales_with_reach():
    slow = core(align_mode="pure").compute(np.array([[0.3, 0.0], [0.5, 0.0]]), FAR_AHEAD)
    fast = core(align_mode="pure").compute(np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]]), FAR_AHEAD)
    assert 0 < slow.vx < fast.vx


def test_no_waypoints():
    assert core(align_mode="pure").compute(None, FAR_AHEAD).mode == "no_waypoints"


def test_clamp():
    c = clamp_command(Command(vx=3, vy=-2, wz=-5), 0.5, 0.0, 0.8)
    assert (c.vx, c.vy, c.wz) == (0.5, 0.0, -0.8)


def test_goal_blend_pulls_heading_toward_goal():
    wps = np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]])   # SocialNav: straight on
    goal_left = np.array([4.0, 1.5])                         # ~20 deg left, below align_enter
    assert abs(core(goal_blend=0.0).compute(wps, goal_left).wz) < 1e-9
    c = core(goal_blend=0.5).compute(wps, goal_left)
    assert c.mode == "follow" and c.wz == pytest.approx(1.5 * 0.5 * math.atan2(1.5, 4.0))


def test_goal_blend_off_in_pure_mode():
    wps = np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]])
    assert abs(core(goal_blend=0.5, align_mode="pure").compute(wps, np.array([4.0, 1.5])).wz) < 1e-9


def test_goal_blend_keeps_model_stop():
    c = core(goal_blend=0.5).compute(np.array([[0.1, 0.0], [0.2, 0.0]]), np.array([4.0, 1.5]))
    assert c.mode == "model_stop"
