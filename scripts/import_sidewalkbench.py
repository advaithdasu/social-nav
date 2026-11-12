#!/usr/bin/env python3
"""Turn a SidewalkBench scanned scene (huggingface.co/datasets/UCLA-VAIL/SidewalkBench-GS-Assets) into
scenarios for go2_sim.py.

The splat itself is converted separately, with 3DGRUT's transcode script (docs/SPLATS.md). This script does
the rest:

  mesh.ply        -> collider.usdc  (scene.collider; needs pxr, e.g. usd-core)
  annotation.json -> demos/scenarios/sb_<scene>_<route>.yaml, one per route: start, goal, coarse route,
                     the route's pedestrians as scripted mannequins
  semantic grid   -> referenced as regions.grid (sidewalk / crosswalk count as walkable)

SidewalkBench scenes are already metric and z-up, and the splat, mesh and annotations share one frame, so
scene.transform stays the identity. The ground is not at z = 0 (about -2.4 to -0.5 m in
ucla_sidewalk_backward), so ground_z, ray_top and robot.start_z are set from the semantic grid's heights.

Usage (paths in the YAML are relative to --work, so the scene dir has to be under it):
  # on the GPU machine: just the collider (the scenarios live in the repo)
  uv run --no-project --with usd-core --with numpy --with pyyaml python -I \\
      scripts/import_sidewalkbench.py $WORK/splats/sidewalkbench/ucla_sidewalk_backward --skip-scenarios
  # locally, with annotation.json and the semantic grid in <dir>/splats/sidewalkbench/<scene>/:
  python3 scripts/import_sidewalkbench.py <dir>/splats/sidewalkbench/<scene> --work <dir> \\
      --scenarios demos/scenarios --skip-mesh
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import yaml

PED_SPEED = 1.2          # m/s, walking pedestrians
PED_SPACING = 1.0        # m between pedestrian path points
ROBOT_SPEED_EST = 0.5    # m/s, for the timeout (route length / this + 60 s)


# ----------------------------------------------------------------------------- mesh

def read_ply_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Binary little-endian PLY with float vertex properties and a face list -> (V, 3) points, (F, 3) triangles."""
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            line = line.decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        data = fh.read()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: only binary_little_endian PLY is supported")
    sizes = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4",
             "int32": "i4", "uint": "u4", "uint32": "u4", "short": "i2", "ushort": "u2"}
    elements, cur = [], None
    for line in header:
        tok = line.split()
        if tok[0] == "element":
            cur = {"name": tok[1], "count": int(tok[2]), "props": []}
            elements.append(cur)
        elif tok[0] == "property":
            cur["props"].append(tok[1:])
    off, verts, faces = 0, None, None
    for el in elements:
        if el["name"] == "vertex":
            dt = np.dtype([(p[1], "<" + sizes[p[0]]) for p in el["props"]])
            arr = np.frombuffer(data, dtype=dt, count=el["count"], offset=off)
            off += dt.itemsize * el["count"]
            verts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
        elif el["name"] == "face":
            (_, cnt_t, idx_t, _name), = el["props"]
            dt = np.dtype([("n", "<" + sizes[cnt_t]), ("v", "<" + sizes[idx_t], 3)])
            arr = np.frombuffer(data, dtype=dt, count=el["count"], offset=off)
            if not np.all(arr["n"] == 3):
                raise ValueError(f"{path}: only triangle faces are supported")
            off += dt.itemsize * el["count"]
            faces = arr["v"].astype(np.int32)
        else:
            raise ValueError(f"{path}: unexpected element {el['name']}")
    if verts is None or faces is None:
        raise ValueError(f"{path}: needs vertex and face elements")
    return verts, faces


def write_collider(verts: np.ndarray, faces: np.ndarray, out: str) -> None:
    from pxr import Gf, Usd, UsdGeom, Vt  # noqa: F401

    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/collider")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/collider/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1))))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    stage.GetRootLayer().Save()


# ----------------------------------------------------------------------------- routes

def resample(points, spacing: float) -> np.ndarray:
    """Polyline -> points every `spacing` metres along it (first and last kept)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] == 0:
        return pts[:1]
    s = np.append(np.arange(0.0, cum[-1], spacing), cum[-1])
    return np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], axis=1)


def polyline_length(points) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


class HeightGrid:
    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.origin = np.asarray(z["origin_xy"], np.float64).reshape(2)
        self.res = float(np.asarray(z["resolution_m"]).reshape(-1)[0])
        self.z = np.asarray(z["semantic_z"], np.float64)
        self.walkable = np.asarray(z["walkable"]).astype(bool)

    def at(self, xy) -> float:
        j = int(math.floor((xy[0] - self.origin[0]) / self.res))
        i = int(math.floor((xy[1] - self.origin[1]) / self.res))
        if not (0 <= i < self.z.shape[0] and 0 <= j < self.z.shape[1]) or not np.isfinite(self.z[i, j]):
            raise ValueError(f"no ground height at {xy}")
        return float(self.z[i, j])

    def walkable_range(self) -> tuple[float, float]:
        v = self.z[self.walkable & np.isfinite(self.z)]
        return float(v.min()), float(v.max())


def r2(v) -> list[float]:
    return [round(float(a), 3) for a in v]


def pedestrians(route: dict) -> list[dict]:
    """Static ones stand facing their yaw (an endless start delay); a walking one walks the route
    centerline from its spawn point toward the start and back, like SidewalkBench's (which also steer
    around the robot with ORCA; ours don't react)."""
    out = []
    for p in route.get("static_pedestrians", []):
        x, y = p["xy"]
        h = math.radians(float(p.get("yaw_deg", 0.0)))
        out.append({"path": [r2([x, y]), r2([x + 0.05 * math.cos(h), y + 0.05 * math.sin(h)])],
                    "speed": 1.0, "mode": "once", "start_delay": 1.0e6})
    cl = np.asarray(route["centerline_xy"], np.float64)
    for p in route.get("dynamic_pedestrians", []):
        k = int(np.argmin(np.linalg.norm(cl - np.asarray(p["xy"])[None], axis=1)))
        if k < 2:
            continue
        path = resample(np.vstack([np.asarray(p["xy"])[None], cl[k::-1]]), PED_SPACING)
        out.append({"path": [r2(q) for q in path], "speed": PED_SPEED, "mode": "pingpong", "start_delay": 0.0})
    return out


def scenario(scene: str, route: dict, rel: str, splat_name: str, hg: HeightGrid, spacing: float,
             grid_name: str) -> dict:
    sx, sy = route["start"]["xy"]
    gx, gy = route["goal"]["xy"]
    cl = route["centerline_xy"]
    wp = resample(cl, spacing)[1:-1]                          # coarse turn points; the goal comes last anyway
    lo, _ = hg.walkable_range()
    route_hi = max(hg.at(q) for q in resample(cl, 1.0))
    ground_z = math.floor((lo - 0.5) * 10) / 10              # safety plane under the collider's holes
    length = polyline_length(cl)
    return {
        "name": f"sb_{scene}_{route['id']}",
        "seed": 0,
        "scene": {
            "type": "splat",
            "usdz": f"{rel}/{splat_name}",
            "collider": f"{rel}/collider.usdc",
            "transform": {"translate": [0.0, 0.0, 0.0], "rotate_xyz_deg": [0.0, 0.0, 0.0], "scale": 1.0},
            "ground_plane": True,
            "ground_z": ground_z,
            # ground ray casts start 1 m above the highest ground on the route (they take the highest hit,
            # so starting higher risks hitting trees and signs in the mesh)
            "ray_top": round(route_hi + 1.0 - ground_z, 2),
        },
        "robot": {"start": [round(sx, 3), round(sy, 3), round(math.radians(float(route["start"]["yaw_deg"])), 4)],
                  "start_z": round(hg.at((sx, sy)), 3)},
        "goal": r2([gx, gy]),
        "route": [r2(q) for q in wp],
        "timeout_s": int(math.ceil(length / ROBOT_SPEED_EST + 60)),
        "regions": {"grid": f"{rel}/{grid_name}", "default": "off_sidewalk", "walkable": ["sidewalk", "crosswalk"]},
        "pedestrians": pedestrians(route),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dir", help="downloaded scene folder (gs.ply, mesh.ply, annotation.json, ...)")
    ap.add_argument("--work", default=os.environ.get("WORK") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="repo root that scenario paths are relative to (default: $WORK, else this repo)")
    ap.add_argument("--scenarios", default=None, help="output folder (default: <work>/demos/scenarios)")
    ap.add_argument("--splat-name", default="scene.usdz", help="converted splat file in scene_dir")
    ap.add_argument("--route-spacing", type=float, default=10.0, help="metres between coarse route waypoints")
    ap.add_argument("--skip-mesh", action="store_true", help="don't (re)write collider.usdc")
    ap.add_argument("--skip-scenarios", action="store_true",
                    help="only write collider.usdc (on the GPU machine: scenarios come from the repo, and "
                         "sync_to_remote.sh --delete would remove ones written there)")
    ap.add_argument("--routes", nargs="*", help="only these route ids (default: all)")
    a = ap.parse_args()

    sd = os.path.abspath(a.scene_dir)
    work = os.path.abspath(a.work)
    rel = os.path.relpath(sd, work)
    if rel.startswith(".."):
        sys.exit(f"{sd} is not under {work}; scenario paths are relative to $WORK")
    with open(os.path.join(sd, "annotation.json")) as fh:
        ann = json.load(fh)
    scene = ann.get("scene") or os.path.basename(sd)
    grid_name = "semantic_grid_0p1m.npz"
    hg = HeightGrid(os.path.join(sd, grid_name))

    if not a.skip_mesh:
        verts, faces = read_ply_mesh(os.path.join(sd, "mesh.ply"))
        out = os.path.join(sd, "collider.usdc")
        write_collider(verts, faces, out)
        print(f"{out}: {len(verts)} vertices, {len(faces)} triangles, "
              f"z {verts[:, 2].min():.2f}..{verts[:, 2].max():.2f}")
    if not os.path.exists(os.path.join(sd, a.splat_name)):
        print(f"note: {os.path.join(sd, a.splat_name)} doesn't exist yet (convert gs.ply with 3DGRUT)")

    if a.skip_scenarios:
        return 0
    out_dir = a.scenarios or os.path.join(work, "demos", "scenarios")
    os.makedirs(out_dir, exist_ok=True)
    for route in ann["routes"]:
        if a.routes and route["id"] not in a.routes:
            continue
        sc = scenario(scene, route, rel, a.splat_name, hg, a.route_spacing, grid_name)
        path = os.path.join(out_dir, sc["name"] + ".yaml")
        with open(path, "w") as fh:
            fh.write(f"# Generated by scripts/import_sidewalkbench.py from {rel}/annotation.json "
                     f"({route.get('mode', '?')}, {polyline_length(route['centerline_xy']):.0f} m).\n")
            yaml.safe_dump(sc, fh, sort_keys=False, default_flow_style=None, width=120)
        print(f"{path}: {len(sc['route'])} waypoints, {len(sc['pedestrians'])} pedestrians, "
              f"start_z {sc['robot']['start_z']}, ground_z {sc['scene']['ground_z']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
