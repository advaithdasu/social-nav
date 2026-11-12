"""Probe: make an Isaac 6.2 character play the walk-in-place SkelAnimation.

Renders a fixed camera at two timeline times for several binding strategies and
reports joint-transform changes, to find one that animates.
  python sim/probe_people.py --gpu 0
"""

import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
args, _ = parser.parse_known_args()

# Kit defaults to "portable" mode rooted in the Isaac Sim install (writes kit/cache, kit/logs, kit/data
# there). Point it at $WORK instead so the shared install stays untouched.
if "--portable-root" not in sys.argv:
    sys.argv += ["--portable-root", os.path.join(os.environ.get("WORK", os.getcwd()), "cache", "kit_portable")]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False,
                     "renderer": "RaytracedLighting", "width": 640, "height": 480,
                     "extra_args": ["--/rtx/verifyDriverVersion/enabled=false"]})

import omni.kit.app  # noqa: E402

_em = omni.kit.app.get_app().get_extension_manager()
for _ext in os.environ.get("PROBE_EXTS", "omni.anim.skelJoint,omni.anim.graph.core").split(","):
    if _ext:
        ok = _em.set_extension_enabled_immediate(_ext, True)
        print(f"[people] enable {_ext}: {ok}", flush=True)
app.update()

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSkel  # noqa: E402

A = get_assets_root_path()
OUT = os.path.join(os.environ.get("WORK", "."), "logs", "probe_people")
os.makedirs(OUT, exist_ok=True)
stage_utils.create_new_stage()
st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdLux.DomeLight.Define(st, "/World/dome").CreateIntensityAttr(1500)
WALK = f"{A}/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd"

strategies = ["skeleton_rel", "skelroot_rel", "anim_under_skelroot"]
for i, strat in enumerate(strategies):
    root = st.DefinePrim(f"/World/p{i}", "Xform")
    UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(0.0, (i - 1) * 1.5, 0.0))
    body = st.DefinePrim(f"/World/p{i}/body")
    body.GetReferences().AddReference(f"{A}/Isaac/People/Characters/biped_demo/biped_demo_meters.usd")
    UsdGeom.XformCommonAPI(root).SetRotate(Gf.Vec3f(90.0, 0, 90.0 * i), UsdGeom.XformCommonAPI.RotationOrderXYZ)  # Y-up asset -> Z-up; facing check
    skels = [p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Skeleton)]
    sroots = [p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Root)]
    skel, sroot = skels[0], sroots[0]
    existing = UsdSkel.BindingAPI(skel).GetAnimationSourceRel().GetTargets()
    existing_root = UsdSkel.BindingAPI(sroot).GetAnimationSourceRel().GetTargets()
    print(f"[people] {strat}: skel={skel.GetPath()} existing anim on skel={existing} on root={existing_root} "
          f"apis={sroot.GetAppliedSchemas()}", flush=True)
    if strat == "anim_under_skelroot":
        ap = st.DefinePrim(sroot.GetPath().AppendChild("walk_anim"))
    else:
        ap = st.DefinePrim(f"/World/anims/walk_{i}")
    ap.GetReferences().AddReference(WALK)
    target = skel if strat != "skelroot_rel" else sroot
    UsdSkel.BindingAPI.Apply(target).CreateAnimationSourceRel().SetTargets([ap.GetPath()])
    print(f"[people] {strat}: anim prim {ap.GetPath()} type={ap.GetTypeName()} isAnim={ap.IsA(UsdSkel.Animation)} "
          f"joints={len(UsdSkel.Animation(ap).GetJointsAttr().Get() or [])} skel_joints={len(UsdSkel.Skeleton(skel).GetJointsAttr().Get() or [])}",
          flush=True)

from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402

cam_p = "/World/cam"
c = UsdGeom.Camera.Define(st, cam_p)
c.CreateFocalLengthAttr(18.0)
xf = UsdGeom.Xformable(c)
xf.AddTranslateOp().Set(Gf.Vec3d(5.0, 0.0, 1.0))
xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.5, 0.5, 0.5, 0.5))  # look toward -X
sensor = CameraSensor(RtxCamera(cam_p, reset_xform_op_properties=False), resolution=(480, 640), annotators=["rgb"])
tl = omni.timeline.get_timeline_interface()
tl.set_end_time(1000)
tl.play()
from PIL import Image  # noqa: E402

cache = UsdSkel.Cache()
for k, steps in enumerate([5, 40, 80]):
    for _ in range(steps):
        app.update()
    t = tl.get_current_time()
    data = sensor.get_data("rgb")
    arr = data[0] if isinstance(data, tuple) else data
    arr = np.asarray(arr.numpy() if hasattr(arr, "numpy") else arr)
    Image.fromarray(arr[..., :3].astype(np.uint8)).save(os.path.join(OUT, f"t{k}.png"))
    tc = t * st.GetTimeCodesPerSecond()
    for i, strat in enumerate(strategies):
        sroot = [p for p in Usd.PrimRange(st.GetPrimAtPath(f"/World/p{i}")) if p.IsA(UsdSkel.Root)][0]
        q = cache.GetSkelQuery(UsdSkel.Skeleton([p for p in Usd.PrimRange(sroot) if p.IsA(UsdSkel.Skeleton)][0]))
        cache.Populate(UsdSkel.Root(sroot), Usd.TraverseInstanceProxies())
        xf_ = q.ComputeJointLocalTransforms(Usd.TimeCode(tc)) if q else None
        sig = float(np.abs(np.array([list(Gf.Quatd(m.ExtractRotationQuat()).GetImaginary()) for m in xf_[:40]])).sum()) if xf_ else None
        print(f"[people] t={t:.2f}s tc={tc:.0f} {strat}: animQuery={bool(q.GetAnimQuery()) if q else None} joint_sig={sig}",
              flush=True)
print("[people] DONE", flush=True)
app.close()
