import math

import numpy as np
import pytest
from socialnav_ros.follower import PathFollower
from socialnav_ros.geometry import model_to_robot, robot_to_model, robot_to_world, world_to_robot
from socialnav_ros.tracking import Frame, FrameHistory, PeopleTracker

AHEAD = np.array([10.0, 0.0])


def straight(reach, angle=0.0):
    r = np.linspace(reach / 5, reach, 5)
    return np.stack([r * math.cos(angle), r * math.sin(angle)], axis=1)


# frames

def test_model_frame_axes():
    np.testing.assert_allclose(robot_to_model([[2.0, 0.0]], 0.5), [[0.0, 4.0]])     # ahead is +Y
    np.testing.assert_allclose(robot_to_model([[0.0, -1.0]], 0.5), [[2.0, 0.0]])    # right is +X
    pts = np.random.default_rng(0).normal(size=(8, 5, 2))
    np.testing.assert_allclose(model_to_robot(robot_to_model(pts, 0.4), 0.4), pts)


def test_world_and_robot_frame():
    here, yaw = [3.0, -2.0], math.pi / 2
    np.testing.assert_allclose(world_to_robot([[3.0, -1.0]], here, yaw), [[1.0, 0.0]], atol=1e-12)
    pts = np.array([[1.0, 2.0], [-4.0, 0.5]])
    np.testing.assert_allclose(robot_to_world(world_to_robot(pts, here, yaw), here, yaw), pts)


# follower

def test_follows_the_path():
    f = PathFollower()
    vx, wz = f.command(straight(1.4), AHEAD)
    assert vx == pytest.approx(1.4) and wz == 0
    assert f.command(straight(1.4, 0.3), AHEAD)[1] > 0 > f.command(straight(1.4, -0.3), AHEAD)[1]


def test_short_paths_slow_it_down_and_stop_it():
    f = PathFollower()
    assert 0 < f.command(straight(0.5), AHEAD)[0] < 1.0
    assert f.command(straight(0.2), AHEAD) == (0.0, 0.0)


def test_stops_at_the_goal():
    assert PathFollower().command(straight(1.4), np.array([0.3, 0.1])) == (0.0, 0.0)


def test_turns_around_until_it_faces_the_goal():
    f = PathFollower()
    assert f.command(straight(1.4), np.array([0.0, -8.0])) == (0.0, -0.7)
    assert f.command(straight(1.4), np.array([8.0, -4.0]))[0] == 0.0        # 27 degrees, not there yet
    assert f.command(straight(1.4), np.array([8.0, -1.0]))[0] > 0.0


# history and people

def test_history_picks_frames_one_second_apart():
    h = FrameHistory()
    for t in np.arange(0, 10.01, 0.2):
        assert h.wants(t)
        h.add(Frame(t, None, t, 0.0, 0.0))
    assert not h.wants(10.1)
    assert [round(f.t, 1) for f in h.select()] == [6.0, 7.0, 8.0, 9.0, 10.0]


def test_history_repeats_the_oldest_frame_at_the_start():
    h = FrameHistory()
    for t in (0.0, 0.5, 1.0, 1.5):
        h.add(Frame(t, None, t, 0.0, 0.0))
    times = [f.t for f in h.select()]
    assert len(times) == 5 and times[0] == times[1] == 0.0 and times[-1] == 1.5


def test_tracker_estimates_velocity():
    tracker = PeopleTracker()
    for t in np.arange(0, 2, 0.1):
        tracker.update(t, [[1.2 * t, 3.0]])
    pos, vel = tracker.at(3.0)
    np.testing.assert_allclose(vel, [[1.2, 0.0]], atol=1e-3)
    np.testing.assert_allclose(pos, [[3.6, 3.0]], atol=1e-2)
