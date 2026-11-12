import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from regions import RegionMap  # noqa: E402
from sim_core import (GO2_DEFAULT_Q, MetricsTracker, RouteTracker, _upgrade_csv_header, curb_probe_layout,  # noqa: E402
                      go2_observation, go2_policy_input, ground_height, load_scenario, normalize_transform,
                      resolve_path, transform_matrix)

SCEN = os.path.join(os.path.dirname(__file__), "..", "..", "demos", "scenarios")

STREET = {"default": "grass", "walkable": ["sidewalk", "path", "crosswalk"], "shapes": [
    {"kind": "road", "rect": [-20, -9, 40, -2]},
    {"kind": "sidewalk", "polygon": [[-20, -2], [40, -2], [40, 1.5], [-20, 1.5]]},
    {"kind": "crosswalk", "rect": [10, -9, 13, -2]},
    {"kind": "path", "points": [[2, 1.5], [2, 10], [8, 14]], "width": 2.0},
]}


# ----------------------------------------------------------------------------- regions

@pytest.mark.parametrize("xy,kind", [((0, 0), "sidewalk"), ((0, -5), "road"), ((11, -5), "crosswalk"),
                                     ((0, 10), "grass"), ((2.5, 6), "path"), ((5, 12), "path"),
                                     ((-20, 0), "sidewalk"), ((100, 100), "grass")])
def test_region_kinds(xy, kind):
    assert RegionMap(STREET).kind_at(xy) == kind


def test_concave_polygon():
    m = RegionMap({"shapes": [{"kind": "L", "polygon": [[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]]}]})
    assert m.kind_at((0.5, 3)) == "L" and m.kind_at((3, 0.5)) == "L"
    assert m.kind_at((3, 3)) == "unlabelled"


def test_walkable_fraction_on_segment():
    m = RegionMap(STREET)
    assert m.walkable_fraction_on_segment((-10, 0), (30, 0)) == 1.0
    assert m.walkable_fraction_on_segment((0, 0), (0, 20)) < 0.2


def _grid_npz(path):
    """4 x 6 cells of 0.5 m from (-1, 2): x in [-1, 2), y in [2, 4). Sidewalk in columns 0-2, a crosswalk
    cell inside it at row 1 / column 1, curb in column 3."""
    sidewalk, cross, curb = (np.zeros((4, 6), np.uint8) for _ in range(3))
    sidewalk[:, :3] = 1
    cross[1, 1] = 1
    curb[:, 3] = 1
    np.savez(path, origin_xy=np.array([-1.0, 2.0], np.float32), resolution_m=np.array([0.5], np.float32),
             sidewalk=sidewalk, semantic_crosswalk=cross, curb=curb)
    return str(path)


def test_semantic_grid(tmp_path):
    g = _grid_npz(tmp_path / "grid.npz")
    m = RegionMap({"grid": g, "default": "off", "walkable": ["sidewalk", "crosswalk"]})
    assert m.kind_at((-0.9, 2.1)) == "sidewalk"
    assert m.kind_at((-0.2, 2.7)) == "crosswalk"     # column 1, row 1
    assert m.kind_at((0.7, 3.9)) == "curb"
    assert m.kind_at((1.6, 3.0)) == "off"            # inside the grid, no label
    assert m.kind_at((-1.1, 3.0)) == "off" and m.kind_at((0.0, 4.01)) == "off"   # outside the grid
    m2 = RegionMap({"grid": g, "default": "off", "shapes": [{"kind": "road", "rect": [-1, 2, -0.5, 2.5]}]})
    assert m2.kind_at((-0.9, 2.1)) == "road"         # shapes are painted over the grid
    assert not m.is_walkable((0.7, 3.0)) and m.is_walkable((-0.2, 2.7))


def test_grid_path_resolved_against_work(monkeypatch, tmp_path):
    _grid_npz(tmp_path / "grid.npz")
    monkeypatch.setenv("WORK", str(tmp_path))
    yml = tmp_path / "s.yaml"
    yml.write_text("regions: {grid: grid.npz}\n")
    assert load_scenario(str(yml))["regions"]["grid"] == str(tmp_path / "grid.npz")


@pytest.mark.parametrize("bad", [{"kind": "x"}, {"kind": "x", "polygon": [[0, 0], [1, 1]]},
                                 {"kind": "x", "points": [[0, 0]], "width": 1.0}])
def test_bad_shapes_fail_early(bad):
    with pytest.raises(ValueError):
        load_scenario(None, {"regions": {"shapes": [bad]}})


def test_metrics_region_use():
    sc = load_scenario(None, {"goal": [50, 0], "regions": STREET})
    m = MetricsTracker(sc)
    # 6 m along the sidewalk, then 4 m north onto the lawn (sidewalk ends at y = 1.5)
    pts = [np.array([x, 0.0]) for x in np.linspace(-8, -2, 61)] + [np.array([-2.0, y]) for y in np.linspace(0.1, 4.0, 40)]
    for i, p in enumerate(pts):
        m.update(i * 0.1, p, [])
    assert m.m.offpath_m == pytest.approx(2.5, abs=0.15)
    assert m.m.offpath_entries == 1
    assert 0.7 < m.m.walkable_frac < 0.8
    assert m.m.extra["region_m"]["grass"] == pytest.approx(m.m.offpath_m)


def test_no_region_metrics_without_regions():
    m = MetricsTracker(load_scenario(os.path.join(SCEN, "ground.yaml")))
    m.update(0.0, np.zeros(2), [])
    assert m.m.walkable_frac is None and m.m.offpath_m is None


# ----------------------------------------------------------------------------- splat scenes

def test_splat_scene_defaults_and_paths(monkeypatch):
    monkeypatch.setenv("WORK", "/work")
    sc = load_scenario(None, {"scene": {"type": "splat", "usdz": "splats/a/scene.usdz",
                                        "transform": {"rotate_xyz_deg": [90, 0, 0], "scale": 2.0}}})
    s = sc["scene"]
    assert s["usdz"] == "/work/splats/a/scene.usdz" and s["collider"] is None
    assert s["transform"]["scale"] == [2.0, 2.0, 2.0] and s["transform"]["translate"] == [0.0, 0.0, 0.0]
    assert s["collider_transform"] == s["transform"] and s["ground_plane"] and s["ground_z"] == 0.0


def test_splat_needs_usdz_and_known_types():
    with pytest.raises(ValueError):
        load_scenario(None, {"scene": {"type": "splat"}})
    with pytest.raises(ValueError):
        load_scenario(None, {"scene": {"type": "city"}})


def test_resolve_path_keeps_absolute_and_urls(monkeypatch):
    monkeypatch.setenv("WORK", "/work")
    assert resolve_path("/a/b.usdz") == "/a/b.usdz"
    assert resolve_path("omniverse://host/x.usd") == "omniverse://host/x.usd"
    assert resolve_path("x.usd") == "/work/x.usd" and resolve_path(None) is None


def test_transform_matrix_y_up_to_z_up():
    # a y-up splat rotated +90 deg about X: file +y (up) -> world +z, then scaled and moved
    t = normalize_transform({"translate": [1, 2, 3], "rotate_xyz_deg": [90, 0, 0], "scale": 2.0})
    m = transform_matrix(t)
    np.testing.assert_allclose(m @ [0, 1, 0, 1], [1, 2, 5, 1], atol=1e-9)
    np.testing.assert_allclose(m @ [1, 0, 0, 1], [3, 2, 3, 1], atol=1e-9)


def test_transform_rotation_order_is_x_then_z():
    t = normalize_transform({"rotate_xyz_deg": [90, 0, 90]})
    # file +y -> (Rx) world +z -> (Rz) still +z; file +x -> (Rx) +x -> (Rz) +y
    np.testing.assert_allclose(transform_matrix(t) @ [0, 1, 0, 1], [0, 0, 1, 1], atol=1e-9)
    np.testing.assert_allclose(transform_matrix(t) @ [1, 0, 0, 1], [0, 1, 0, 1], atol=1e-9)


# ----------------------------------------------------------------------------- misc sim_core

def test_route_tracker_advances_then_holds_goal():
    r = RouteTracker([[5, 0], [5, 5]], [10, 5], radius=1.0)
    assert r.target.tolist() == [5, 0]
    assert not r.update([0, 0]) and r.update([4.5, 0]) and r.target.tolist() == [5, 5]
    assert r.update([5, 5]) and r.target.tolist() == [10, 5]
    assert not r.update([10, 5]) and r.target.tolist() == [10, 5]


def test_go2_observation_layout():
    q = np.array([0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)])   # yaw +90 deg (xyzw)
    obs = go2_observation(q, [0, 1.0, 0], [0, 0, 0.5], [0.4, 0, 0.2], GO2_DEFAULT_Q, np.zeros(12), np.ones(12))
    assert obs.shape == (48,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[0:3], [1.0, 0, 0], atol=1e-6)    # world +y = body +x after a 90 deg yaw
    np.testing.assert_allclose(obs[3:6], [0, 0, 0.5], atol=1e-6)
    np.testing.assert_allclose(obs[6:9], [0, 0, -1.0], atol=1e-6)   # projected gravity, upright
    np.testing.assert_allclose(obs[9:12], [0.4, 0, 0.2])
    np.testing.assert_allclose(obs[12:24], 0.0)                      # at the default pose
    np.testing.assert_allclose(obs[36:48], 1.0)


def test_csv_header_upgrade(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("a,b\n1,2\n")
    assert _upgrade_csv_header(str(p), ["a", "b", "c"]) is None
    assert p.read_text().splitlines() == ["a,b,c", "1,2,"]


def test_csv_with_other_columns_is_moved_aside(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("a,paved_frac\n1,0.5\n")
    bak = _upgrade_csv_header(str(p), ["a", "walkable_frac"])
    assert bak == f"{p}.1.bak" and not p.exists()
    assert open(bak).read().splitlines()[0] == "a,paved_frac"


def test_rough_policy_input_appends_a_zero_height_scan():
    obs = np.arange(48, dtype=np.float32)
    assert go2_policy_input(obs, "flat") is obs
    x = go2_policy_input(obs, "rough")
    assert x.shape == (235,) and x.dtype == np.float32
    np.testing.assert_array_equal(x[:48], obs)
    assert not x[48:].any()


@pytest.mark.parametrize("ang", [0.0, 30.0])
def test_curb_probe_trials_cross_their_platform(ang):
    heights = [0.05, 0.1, 0.15]
    blocks, trials = curb_probe_layout(heights, [0.5, 1.0], approach_deg=(ang,))
    assert len(blocks) == 3 and len(trials) == 6
    for b in blocks:  # platforms are separate, on the 80 m test floor
        assert -40 < b["x0"] < b["x1"] < 40
    for b0, b1 in zip(blocks[:-1], blocks[1:]):
        assert b0["x1"] < b1["x0"]
    for tr in trials:
        b = next(b for b in blocks if b["h"] == tr["h"])
        x, y, yaw = tr["start"]
        assert ground_height(blocks, (x, y)) == 0.0
        d = np.array([math.cos(yaw), math.sin(yaw)])
        for yy in np.linspace(0.05, b["y1"] - 0.05, 20):   # straight walk stays on its own platform
            p = np.array([x, y]) + d * (yy - y) / d[1]
            assert ground_height(blocks, p) == tr["h"], (tr, p)
        p_after = np.array([x, y]) + d * (b["y1"] + 1.0 - y) / d[1]
        assert ground_height(blocks, p_after) == 0.0
