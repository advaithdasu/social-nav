"""Converts a SidewalkBench scene's mesh.ply to collider.usdc, the invisible surface that the robot walks on.

    uv run --with usd-core --with trimesh scene_tools/make_collider.py splats/9am
"""

import os
import sys

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, Vt

folder = sys.argv[1]
mesh = trimesh.load(os.path.join(folder, "mesh.ply"), process=False)
out = os.path.join(folder, "collider.usdc")

stage = Usd.Stage.CreateNew(out)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/collider").GetPrim())
prim = UsdGeom.Mesh.Define(stage, "/collider/mesh")
prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(mesh.vertices, dtype=np.float32)))
prim.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype=np.int32)))
prim.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(mesh.faces, dtype=np.int32).reshape(-1)))
prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
stage.GetRootLayer().Save()
print(f"wrote {out}: {len(mesh.faces)} triangles")
