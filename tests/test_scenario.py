import numpy as np
import pytest
from make_scenario import ROBOT_DELAY, ROBOT_SPEED, Line, cut, join_centerlines, place_person


def centerline(name, a, b, crosswalk=False):
    n = int(10 * np.linalg.norm(np.subtract(b, a))) + 1
    return {"id": name, "closed": False, "crosswalk": crosswalk, "xy": np.linspace(a, b, n).tolist()}


# two sidewalks 10 m apart, and a crosswalk between them that is stored from the far side to the near one
STREET = [centerline("near", (0, 0), (20, 0)), centerline("cross", (12, 9), (12, 1), crosswalk=True),
          centerline("far", (0, 10), (30, 10))]


@pytest.mark.parametrize("spec, start, end, length", [("near+cross+far", (0, 0), (30, 10), 12 + 10 + 18),
                                                      ("near:r+cross+far:r", (20, 0), (0, 10), 8 + 10 + 12)])
def test_joining_centerlines_over_a_crosswalk(spec, start, end, length):
    pts, closed = join_centerlines(STREET, spec)
    assert not closed and np.allclose(pts[0], start) and np.allclose(pts[-1], end)
    assert np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() == pytest.approx(length, abs=0.3)


def test_cut():
    pts = cut(np.array([[0.0, 0.0], [20.0, 0.0]]), False, 5, 15, 2.5)
    np.testing.assert_allclose(pts[:, 0], [5, 7.5, 10, 12.5, 15])
    with pytest.raises(SystemExit):
        cut(np.array([[0.0, 0.0], [20.0, 0.0]]), False, 5, 25, 2.5)


@pytest.mark.parametrize("person", [{"toward": 20, "d": 0.5, "speed": 1.2}, {"along": 40, "d": -0.5, "speed": 0.6},
                                    {"toward": 20, "d": 0.5, "speed": 1.2, "from": 25}])
def test_people_are_met_where_they_should_be(person):
    line = Line([[0, 0], [100, 0]])
    p = place_person(person, line, last_s=100, route_length=60)
    meet_s = person.get("toward", person.get("along"))
    t = ROBOT_DELAY + meet_s / ROBOT_SPEED - p["start_delay"]
    path = np.array(p["path"])
    direction = np.sign(path[-1, 0] - path[0, 0])
    assert path[0, 0] + direction * p["speed"] * t == pytest.approx(meet_s, abs=0.05)
    assert np.allclose(path[:, 1], person["d"])
