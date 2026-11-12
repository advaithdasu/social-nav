import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sim_core import (ChaseRig, GaitShaper, MetricsTracker, PedestrianPath, ReactiveWalker, RouteCarrot, YieldParams,  # noqa: E402
                      dist_point_to_box, is_fallen, load_scenario, obstacle_distance)

SCEN = os.path.join(os.path.dirname(__file__), "..", "..", "demos", "scenarios")


def test_pingpong_path():
    p = PedestrianPath([[0, 0], [10, 0]], speed=1.0, mode="pingpong")
    np.testing.assert_allclose(p.state(5.0)[0], [5, 0])
    pos, heading, moving = p.state(15.0)
    np.testing.assert_allclose(pos, [5, 0])
    assert math.cos(heading) == pytest.approx(-1.0) and moving


def test_once_path_stops():
    p = PedestrianPath([[0, 0], [0, 4]], speed=2.0, mode="once", start_delay=1.0)
    assert not p.state(0.5)[2]
    np.testing.assert_allclose(p.state(2.0)[0], [0, 2])
    pos, _, moving = p.state(10.0)
    np.testing.assert_allclose(pos, [0, 4])
    assert not moving


def test_loop_path():
    p = PedestrianPath([[0, 0], [1, 0], [1, 1]], speed=1.0, mode="loop")
    L = p.length
    np.testing.assert_allclose(p.state(L + 0.5)[0], p.state(0.5)[0])


def test_box_distance():
    assert dist_point_to_box([3, 0], [0, 0], [1, 1], 0.0) == pytest.approx(2.0)
    assert dist_point_to_box([0, 0], [0, 0], [1, 1], 0.0) < 0
    assert dist_point_to_box([0, 3], [0, 0], [1, 2], math.pi / 2) == pytest.approx(2.0)


def test_obstacle_distance_cylinder():
    assert obstacle_distance(np.array([2.0, 0]), {"type": "cylinder", "pos": [0, 0], "radius": 0.5}) == pytest.approx(1.5)


def test_fall():
    assert is_fallen(0.05, 1.0) and is_fallen(0.3, 0.2) and not is_fallen(0.3, 0.99)
    assert not is_fallen(0.14, 0.997)  # normal low walking gait of the bundled policy


def test_metrics_success_and_collisions():
    sc = load_scenario(None, {"goal": [5.0, 0.0], "obstacles": [{"type": "box", "pos": [2.5, 0], "size": [0.2, 0.2]}]})
    m = MetricsTracker(sc)
    for i, x in enumerate(np.linspace(0, 4.5, 46)):
        m.update(i * 0.1, np.array([x, 0.0]), [np.array([3.0, 0.1])])
    assert m.m.success and m.m.time_to_goal_s is not None
    assert m.m.collisions_obstacle == 1 and m.m.collisions_pedestrian == 1
    assert m.m.min_ped_dist_m == pytest.approx(0.1, abs=0.01)
    assert m.done() == "success"
    out = m.finalize("success", 1.0)
    assert out.success_loose is True  # within 3 m with 2 (< 3) collisions


@pytest.mark.parametrize("name", ["ground", "splat_template"])
def test_scenarios_load(name):
    sc = load_scenario(os.path.join(SCEN, f"{name}.yaml"))
    assert sc["name"] == name and len(sc["goal"]) == 2
    for p in sc["pedestrians"]:
        PedestrianPath(p["path"], p["_speed"], p.get("mode", "pingpong"), p["_delay"])


def test_shaper_standstill_is_zero():
    g = GaitShaper()
    assert g.shape(0.0, (0.01, 0.0, 0.02)) == ((0.0, 0.0, 0.0), False)


def test_shaper_start_pulse_then_floor_speed():
    g = GaitShaper()
    cmd, _ = g.shape(0.0, (0.2, 0.0, 0.0))
    assert cmd[0] == pytest.approx(0.5)               # gait-start pulse
    cmd, _ = g.shape(1.0, (0.2, 0.0, 0.0), (0.4, 0.0))
    assert cmd[0] == pytest.approx(0.45)              # floored at v_walk_min, never the trapping 0.2


def test_shaper_inplace_turn_becomes_walking_arc():
    g = GaitShaper()
    g.shape(0.0, (0.0, 0.0, -0.4))
    cmd, _ = g.shape(1.0, (0.0, 0.0, -0.4), (0.4, -0.8))
    assert cmd == (0.45, 0.0, -1.0)


def test_shaper_walking_turn_passthrough():
    g = GaitShaper()
    g.shape(0.0, (0.6, 0.0, -0.3))
    cmd, _ = g.shape(1.0, (0.6, 0.0, -0.3), (0.55, -0.3))
    assert cmd == pytest.approx((0.6, 0.0, -0.3))


def test_shaper_stuck_requests_reinit_once():
    g = GaitShaper()
    g.shape(0.0, (0.5, 0.0, 0.0))
    reinits = [g.shape(t, (0.5, 0.0, 0.0), (0.0, 0.0))[1] for t in np.arange(0.6, 4.0, 0.02)]
    assert sum(reinits) >= 1 and g.n_reinit == sum(reinits)
    # moving -> no reinit
    g2 = GaitShaper()
    g2.shape(0.0, (0.5, 0.0, 0.0))
    assert not any(g2.shape(t, (0.5, 0.0, 0.0), (0.45, 0.0))[1] for t in np.arange(0.6, 4.0, 0.02))


def test_shaper_clamps_to_training_range():
    g = GaitShaper()
    g.shape(0.0, (3.0, 0.0, 3.0))
    cmd, _ = g.shape(1.0, (3.0, 0.0, 3.0), (1.0, 1.0))
    assert cmd == (1.0, 0.0, 1.0)


def test_seed_changes_pedestrians():
    peds = [{"path": [[0, 0], [5, 0]], "speed": 1.2}]
    a = load_scenario(None, {"seed": 1, "pedestrians": peds})
    b = load_scenario(None, {"seed": 2, "pedestrians": peds})
    assert a["pedestrians"][0]["_speed"] != b["pedestrians"][0]["_speed"]


CHASE = {"distance": 3.0, "elevation": 1.5, "look_ahead": 1.0, "target_z": 0.25, "tau_pos_s": 0.25, "tau_yaw_s": 0.8}


def test_chase_first_frame_is_behind_and_above():
    eye, target = ChaseRig(CHASE).update([2.0, 1.0], 0.0, 0.02)
    np.testing.assert_allclose(eye, [-1.0, 1.0, 1.5])
    np.testing.assert_allclose(target, [3.0, 1.0, 0.25])


def test_chase_converges_to_steady_state():
    rig = ChaseRig(CHASE)
    for _ in range(500):
        eye, _ = rig.update([5.0, 0.0], math.pi / 2, 0.02)
    np.testing.assert_allclose(eye[:2], [5.0, -3.0], atol=1e-3)


def test_chase_yaw_takes_short_way_round_the_wrap():
    rig = ChaseRig(CHASE)
    rig.update([0, 0], math.radians(170), 0.02)
    rig.update([0, 0], math.radians(-170), 0.2)
    assert abs(math.degrees(rig.heading)) > 170  # moved 170 -> ~180, not back through 0


def test_chase_smooths_yaw_jitter():
    rig = ChaseRig(CHASE)
    rig.update([0, 0], 0.0, 0.02)
    for i in range(100):
        rig.update([0, 0], 0.15 * (-1) ** i, 0.02)  # +-9 deg gait wobble
    assert abs(rig.heading) < 0.03


def test_chase_follows_ground_height():
    rig = ChaseRig(CHASE)
    eye, target = rig.update([2.0, 1.0], 0.0, 0.02, ground_z=-2.0)
    assert eye[2] == pytest.approx(-0.5) and target[2] == pytest.approx(-1.75)
    for _ in range(300):
        eye, _ = rig.update([2.0, 1.0], 0.0, 0.02, ground_z=-1.0)   # walked up a slope
    assert eye[2] == pytest.approx(0.5, abs=1e-3)


def _walker(**kw):
    return ReactiveWalker(PedestrianPath([[0, 0], [20, 0]], speed=1.0, mode="once"), YieldParams(**kw))


def test_walker_without_robot_follows_path():
    w = _walker()
    for i in range(51):
        p, _, moving = w.step(i * 0.1, None)
    np.testing.assert_allclose(p, [5.0, 0.0], atol=1e-9)
    assert moving


def test_walker_sidesteps_robot_ahead_and_returns():
    w = _walker()
    robot = np.array([6.0, 0.0])   # standing on the path, 6 m ahead of the start
    offsets = []
    for i in range(120):           # 12 s (half speed while passing close)
        p, _, _ = w.step(i * 0.1, robot)
        offsets.append(p[1])
    assert min(offsets) < -0.6     # stepped to its right (-y while walking +x), the robot was dead ahead
    assert p[0] > 6.5              # and got past without stopping
    for i in range(120, 160):
        p, _, _ = w.step(i * 0.1, robot)
    assert abs(p[1]) < 0.05        # back on its path once the robot is behind


def test_walker_steps_away_from_robot_side():
    w = _walker()
    robot = np.array([3.0, -0.5])  # ahead, slightly to the walker's right
    ys = [w.step(i * 0.1, robot)[0][1] for i in range(20)]
    assert ys[-1] > 0.3            # moves left, away from it


def test_walker_stops_when_robot_very_close():
    w = _walker(offset_m=0.0)      # can't sidestep: it has to wait
    robot = np.array([2.5, 0.0])
    for i in range(100):
        p, _, moving = w.step(i * 0.1, robot)
    assert p[0] == pytest.approx(2.5 - 1.0, abs=0.06) and not moving


def test_walker_disabled_is_plain_path():
    w = _walker(enabled=False)
    for i in range(41):
        p, _, _ = w.step(i * 0.1, np.array([2.0, 0.0]))
    np.testing.assert_allclose(p, [4.0, 0.0], atol=1e-9)


def test_walker_keeps_side_through_pingpong_turn():
    w = ReactiveWalker(PedestrianPath([[0, 0], [3, 0]], speed=1.0, mode="pingpong"))
    w.offset, w.side = -0.5, -1.0  # stepped to the right while walking +x (world y = -0.5)
    for i in range(1, 40):
        p, h, _ = w.step(2.9 + i * 0.01, None)
    assert p[1] < -0.2            # after turning around it is still on the same side in the world


# ----------------------------------------------------------------------------- RouteCarrot

def test_carrot_is_lookahead_ahead_on_the_route():
    c = RouteCarrot([0, 0], [[10, 0]], [10, 10], lookahead=4.0)
    assert np.allclose(c.update([0, 0]), [4, 0])
    assert np.allclose(c.update([3, 1.5]), [7, 0])       # off to the side: projected onto the line
    assert np.allclose(c.update([8, -1]), [10, 2])        # wraps round the corner
    assert np.allclose(c.update([10, 9]), [10, 10])       # clamped at the goal


def test_carrot_progress_never_goes_back():
    c = RouteCarrot([0, 0], [[10, 0]], [20, 0], lookahead=2.0)
    c.update([6, 0])
    assert np.allclose(c.update([1, 0]), [8, 0])


def test_carrot_ignores_far_parts_of_a_route_that_doubles_back():
    # out along y = 0 and back along y = 1: standing near the start, the return leg (s ~ 19) is closest to
    # [1, 0.9] but outside the search window
    c = RouteCarrot([0, 0], [[10, 0], [10, 1]], [0, 1], lookahead=1.0, window=5.0)
    assert np.allclose(c.update([1, 0.9]), [2, 0])


def test_carrot_without_route_points_heads_for_the_goal():
    c = RouteCarrot([0, 0], None, [3, 4], lookahead=10.0)
    assert np.allclose(c.update([0, 0]), [3, 4])
