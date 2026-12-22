import math

import numpy as np
from socialnav_ros.planner import CLUTTER_MIN, EDGE_MARGIN, PERSON_MIN, Corridor, LocalPlanner, to_waypoints

NOBODY = np.zeros((0, 2))
X = np.arange(0.0, 40.1, 0.5)
# a straight sidewalk along x that reaches 2.5 m to the left and 1.5 m to the right
SIDEWALK = Corridor(np.stack([X, 0 * X], axis=1), np.full(len(X), 2.5), np.full(len(X), 1.5))


def plan(robot=(5.0, 0.0), yaw=0.0, want=0.0, people=NOBODY, vel=NOBODY, clutter=(), previous=None):
    planner = LocalPlanner(SIDEWALK, clutter)
    planner.offset = previous
    return planner.plan(robot, yaw, want, people, vel)


def closest_person(p, people, vel):
    t = 0.15 * np.arange(1, len(p.path) + 1)
    return min(np.linalg.norm(p.path - (np.array(x) + t[:, None] * np.array(v)), axis=1).min()
               for x, v in zip(people, vel))


def test_follows_socialnav_when_the_way_is_clear():
    p = plan()
    assert abs(p.turn) < 0.02 and p.speed == 1.0 and abs(p.offset) < 0.01
    assert plan(want=math.radians(15)).offset > 0.2


def test_goes_around_litter_on_the_nearer_side():
    for y in (0.1, -0.1):
        p = plan(clutter=[[8.0, y, 0.15]])
        gap = np.linalg.norm(p.path - [8.0, y], axis=1).min() - 0.15
        assert gap >= CLUTTER_MIN and p.speed == 1.0
        assert p.offset * y < 0 and abs(p.offset) < 0.9


def test_moves_over_for_someone_coming_the_other_way():
    people, vel = [[12.0, 0.0]], [[-1.3, 0.0]]
    p = plan(people=people, vel=vel)
    assert closest_person(p, people, vel) >= PERSON_MIN and p.speed > 0


def test_overtakes_a_slow_walker():
    people, vel = [[7.5, -0.4]], [[0.6, 0.0]]
    p = plan(people=people, vel=vel)
    assert p.offset > 0.4 and closest_person(p, people, vel) >= PERSON_MIN


def test_waits_behind_a_slow_walker_while_someone_passes():
    people, vel = [[7.4, -0.45], [7.3, 0.5]], [[0.6, 0.0], [-1.33, 0.0]]
    p = plan(robot=(5.0, -0.5), people=people, vel=vel, previous=-0.45, clutter=[[8.0, -1.1, 0.12]])
    assert p.offset <= -0.3 and 0 < p.speed < 1.0


def test_stops_when_the_sidewalk_is_blocked():
    y = np.arange(-1.5, 2.6, 0.5)
    p = plan(people=np.stack([np.full(len(y), 6.4), y], axis=1), vel=np.zeros((len(y), 2)))
    assert p.speed == 0.0
    # short enough for the follower to stop
    assert np.linalg.norm(to_waypoints(p, (5.0, 0.0))[-1] - [5.0, 0.0]) < 0.35


def test_stays_on_the_sidewalk():
    assert plan(want=-math.pi / 3).offset >= -(1.5 - EDGE_MARGIN) - 0.16


def test_sticks_with_the_side_it_chose():
    clutter = [[8.0, 0.0, 0.15]]
    assert plan(clutter=clutter, previous=0.6).offset > 0 > plan(clutter=clutter, previous=-0.6).offset


def test_continues_a_shift_that_is_under_way():
    flat, turning = plan(previous=0.9, want=0.5), plan(previous=0.9, want=0.5, yaw=0.5)
    y = [np.interp(5.6, p.path[:, 0], p.path[:, 1]) for p in (flat, turning)]
    assert y[1] > y[0] + 0.05


def test_sidewalk_coordinates_around_a_corner():
    c = Corridor([[0, 0], [10, 0], [10, 10]], [2, 2, 2], [2, 2, 2])
    for s, d in ((4.0, 0.7), (17.0, -0.9)):
        p = c.to_world(np.array([s]), np.array([d]))[0]
        assert np.allclose(c.from_world(p), (s, d), atol=0.05)
