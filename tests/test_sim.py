import json
import os

import numpy as np
import pytest
from conftest import ROOT
from sidewalk import SidewalkMap
from sim_core import ChaseCamera, CommandWatchdog, Metrics, RouteCarrot, Walker, load_scenario, shape_command
from spot_policy import SymmetricPolicy, mirror_action, mirror_obs

SCENARIOS = ["city_block", "crosswalks", "residential", "hill"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_load(name):
    path = os.path.join(ROOT, "scenarios", f"{name}.yaml")
    a, b = load_scenario(path), load_scenario(path, seed=1)
    assert a["name"] == name and a["clutter"]["items"]
    assert [p["speed"] for p in a["pedestrians"]] != [p["speed"] for p in b["pedestrians"]]


# policy

def test_mirroring_twice_changes_nothing():
    o = np.random.default_rng(0).normal(size=48).astype(np.float32)
    np.testing.assert_allclose(mirror_obs(mirror_obs(o)), o)


def test_symmetric_policy_mirrors_with_its_input():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(12, 48)).astype(np.float32)
    policy = SymmetricPolicy(lambda o: np.tanh(w @ o))
    o = rng.normal(size=48).astype(np.float32)
    np.testing.assert_allclose(policy(mirror_obs(o)), mirror_action(policy(o)), atol=1e-5)


def test_commands_stay_within_what_the_policy_can_do():
    assert shape_command(0.01, 0.02) == (0.0, 0.0)
    assert shape_command(0.0, -0.4) == (0.5, -0.7)      # turn while walking, not on the spot
    assert shape_command(0.2, 0.0) == (0.5, 0.0)
    assert shape_command(1.2, -0.3) == (1.2, -0.3)
    assert shape_command(3.0, 3.0) == (1.5, 0.8)


def test_watchdog_needs_both_clocks_to_run_out():
    w = CommandWatchdog(0.5)
    assert w.read(100.0, 1.0) == (0.0, 0.0)
    w.receive(1.0, 0.1, 100.0, 1.0)
    assert w.read(108.0, 1.4) == (1.0, 0.1)     # slow simulation: only 0.4 s have passed in it
    assert w.read(100.4, 1.6) == (1.0, 0.1)
    assert w.read(108.0, 1.6) == (0.0, 0.0)


# pedestrians

def test_walker_follows_its_path_and_ignores_a_robot_to_the_side():
    w = Walker([[0, 0], [10, 0]], speed=1.0, start_delay=1.0)
    for t in np.arange(0, 5.01, 0.02):
        w.step(t, [4.0, 1.5])
    np.testing.assert_allclose(w.xy, [4.0, 0.0], atol=0.05)


def test_walker_waits_then_goes_around_a_robot_in_the_way():
    w = Walker([[0, 0], [20, 0]], speed=1.0)
    robot = np.array([5.0, 0.0])
    xy = np.array([w.step(0.02 * k, robot).copy() for k in range(1000)])
    assert np.abs(xy[xy[:, 0] < 3.9, 1]).max() == 0.0           # no early sidestep
    assert np.linalg.norm(xy - robot, axis=1).min() > 0.55
    assert xy[-1, 0] > 8.0


def test_standing_person_stays_put():
    w = Walker([[2, 2], [2.05, 2]], speed=1.0)
    for t in np.arange(0, 3, 0.02):
        w.step(t, [2.5, 2.0])
    np.testing.assert_allclose(w.xy, [2, 2])


# goal, camera, metrics

def test_carrot_stays_ahead_and_never_goes_back():
    c = RouteCarrot([[0, 0], [10, 0], [10, 10]], lookahead=4.0)
    np.testing.assert_allclose(c.update(np.array([3.0, 1.5])), [7, 0])
    np.testing.assert_allclose(c.update(np.array([8.0, -1.0])), [10, 2])
    np.testing.assert_allclose(c.update(np.array([1.0, 0.0])), [10, 2])
    np.testing.assert_allclose(c.update(np.array([10.0, 9.0])), [10, 10])


def test_chase_camera_is_behind_the_robot_and_in_front_of_walls():
    cam = ChaseCamera()
    eye, target = cam.update([2.0, 1.0], 0.0, -1.0, 0.1, lambda *_: None)
    np.testing.assert_allclose(eye, [2.0 - cam.DISTANCE, 1.0, -1.0 + cam.HEIGHT])
    assert target[0] > 2.0
    near, _ = cam.update([2.0, 1.0], 0.0, -1.0, 0.1, lambda *_: 2.0)
    assert np.linalg.norm(near - [2.0, 1.0, 0.0]) == pytest.approx(2.0 - cam.CLEARANCE)


@pytest.fixture
def sidewalk(tmp_path):
    """4 m wide sidewalk along x, from y = -2 to 2, with a crosswalk at the end."""
    grid = np.zeros((60, 200), dtype=np.uint8)
    crosswalk = grid.copy()
    grid[10:50, :150] = 1
    crosswalk[10:50, 150:] = 1
    np.savez(tmp_path / "grid.npz", origin_xy=[0.0, -3.0], resolution_m=[0.1], sidewalk=grid,
             semantic_crosswalk=crosswalk)
    return SidewalkMap(tmp_path / "grid.npz")


def test_sidewalk_edges(sidewalk):
    assert sidewalk.is_walkable([5, 0]) and sidewalk.is_walkable([18, 0])
    assert not sidewalk.is_walkable([5, 2.5]) and not sidewalk.is_walkable([-1, 0])
    c = sidewalk.corridor([[2, 0.5], [12, 0.5]])
    assert c["left"][0] == pytest.approx(1.5, abs=0.11) and c["right"][0] == pytest.approx(2.5, abs=0.11)
    assert len(c["center"]) == len(c["left"]) == len(c["right"])


def test_metrics(sidewalk, tmp_path):
    sc = {"name": "test", "seed": 0, "goal": [10.0, 0.0], "timeout_s": 60,
          "clutter": {"items": [{"h": 0.2, "circles": [[4.0, 0.15, 0.05]]}]}}
    m = Metrics(sc, sidewalk)
    end = None
    for t in np.arange(0, 20, 0.1):
        end = m.update(t, [1.0 + t, 0.0], [np.array([7.0, 0.5]), np.array([5.0, 9.0])])
        if end:
            break
    assert end == "success"
    m.save(tmp_path / "metrics.json", end)
    r = json.loads((tmp_path / "metrics.json").read_text())
    assert r["person_contacts"] == 1 and r["closest_person_m"] == pytest.approx(0.5, abs=0.01)
    assert r["clutter_contacts"] == 1 and r["on_sidewalk"] == 1.0
    assert r["distance_m"] == pytest.approx(8.0, abs=0.11)
