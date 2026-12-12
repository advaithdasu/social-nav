"""SocialNav + Go2 simulation runner (Isaac Sim 6.2, headless, run with Isaac Sim's python).

Owns the scene (a Gaussian-splat USDZ with an invisible collider, or a bare floor for
locomotion tests), physics, the Go2 + frozen Isaac Lab locomotion policy (50 Hz control on
200 Hz physics), sensors, optional scripted pedestrians, episode metrics and recording. Talks ROS 2 through Isaac Sim's
bundled Jazzy rclpy (isaacsim.ros2.bridge libs):

  publishes  /clock /odom /tf /tf_static /joint_states /imu
             /camera/image_raw /camera/camera_info /goal_pose (latched)
             /chase/image_raw (only with --chase-live)
             /sim/pedestrians (PoseArray) /sim/episode (String, JSON)
  subscribes /cmd_vel (Twist; 0.5 s wall-clock watchdog -> zero)
             /socialnav/status (String, JSON; for latency stats)

Usage (see scripts/run_sim.sh):
  python sim/go2_sim.py --scenario demos/scenarios/<splat scene>.yaml --gpu 0 \
      --run-dir demos/runs/<id> [--record] [--exit-on-done] [--goal X Y] [--seed N]
  python sim/go2_sim.py --gate2 ...   # locomotion self-test, no ROS stack needed
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", default=None)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--run-dir", default=None)
parser.add_argument("--metrics-csv", default=None)
parser.add_argument("--goal", type=float, nargs=2, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--timeout", type=float, default=None)
parser.add_argument("--record", action="store_true", help="save chase-cam + head-cam frames for MP4")
parser.add_argument("--hd", action="store_true",
                    help="chase camera at 1920x1080, 30 Hz (default 960x540, 10 Hz), for demo videos; runs slower")
parser.add_argument("--no-people", action="store_true", help="leave out the scenario's pedestrians")
parser.add_argument("--chase-live", action="store_true",
                    help="publish the third-person chase camera on /chase/image_raw (needs ROS; --record saves its frames to disk)")
parser.add_argument("--exit-on-done", action="store_true")
parser.add_argument("--physics-device", default="cpu", choices=["cuda", "cpu"],
                    help="cpu (default): CPU PhysX + Fabric, ~4x faster for one robot; cuda: GPU pipeline")
parser.add_argument("--renderer", default="RaytracedLighting")
parser.add_argument("--no-ros", action="store_true")
parser.add_argument("--stream", action="store_true",
                    help="start with the Isaac Sim WebRTC streaming experience (full UI) instead of plain headless")
parser.add_argument("--public-ip", default=None,
                    help="address the WebRTC client connects to (the host's IP); only used with --stream")
parser.add_argument("--gate2", action="store_true", help="run the Phase-2 locomotion self-test and exit")
parser.add_argument("--loco-sweep", action="store_true", help="measure achieved vs commanded velocities and exit")
parser.add_argument("--diag", action="store_true", help="scripted locomotion diagnostic sequence")
parser.add_argument("--policy", default=None, choices=["auto", "flat", "rough", "sidewalkbench", "bundled"],
                    help="auto: sidewalkbench, handing over to rough while a step (curb) is under or just ahead of "
                         "the robot (ray casts against the scene; Go2.update_terrain); "
                         "flat: Isaac Lab Go2 flat-terrain checkpoint, run by this script (walks at ~0.25 m); "
                         "rough: Isaac Lab Go2 rough-terrain checkpoint (stairs/boxes, blind in practice), for curbs; "
                         "sidewalkbench: SidewalkBench's Go2 flat-terrain policy (Isaac Lab flat task + stance "
                         "regularizers), what their benchmark walks its scanned scenes with; "
                         "bundled: Isaac Sim's RobotPolicyRunner + physx_policy.pt (rough-terrain-trained, crouches). "
                         "Default: the scenario's `policy`, else rough on --curb-probe's raised blocks, else "
                         "auto (DECISIONS #32)")
parser.add_argument("--ped-probe", action="store_true",
                    help="robot standing at the scenario start; render the head camera with no person and with one "
                         "standing person at each of PED_PROBE_SPOTS (ego x ahead, y left), write ped_probe/*.png + "
                         "index.json and exit (no ROS). vlm_server/probe_people.py then asks SocialNav about them")
parser.add_argument("--posture", action="store_true",
                    help="stand, then walk the scenario route at 0.5 / 0.8 / 1.0 m/s and report base height above "
                         "the ground, pitch and roll per speed to posture_<policy>.json; no ROS")
parser.add_argument("--curb-probe", action="store_true",
                    help="step-climbing test: walk up and down platforms of --probe-heights at --probe-speeds, "
                         "straight on and at 30 deg, write curb_probe_<policy>.json and exit (no ROS)")
parser.add_argument("--probe-down", action="store_true",
                    help="with --curb-probe: start 3 m from the platform's far edge, on top, and only step down")
parser.add_argument("--probe-heights", type=float, nargs="+", default=[0.05, 0.08, 0.10, 0.12, 0.15, 0.18])
parser.add_argument("--probe-speeds", type=float, nargs="+", default=[0.5, 0.75, 1.0])
parser.add_argument("--render-hz", type=float, default=None,
                    help="sim-time render rate; physics runs unrendered in between (default: camera rate "
                         "headless, 30 with --stream so the UI stays smooth)")
parser.add_argument("--max-rtf", type=float, default=1.0,
                    help="cap the sim at this multiple of real time (SocialNav's latency is wall-clock, so >1 would "
                         "make it look slower than on a real robot); 0 = uncapped")
parser.add_argument("--preview", action="store_true",
                    help="render an overview, a top-down map (+ pixel->world mapping in preview_topdown.json) and the "
                         "head-camera image to <run-dir>/preview_*.png and exit; for aligning a splat and drawing regions")
parser.add_argument("--cmd-timeout", type=float, default=0.5, help="wall-clock /cmd_vel watchdog (s)")
parser.add_argument("--max-wall", type=float, default=1800.0)
parser.add_argument("--step-dz", type=float, default=None,
                    help="policy auto: ground-height jump (m) between neighbouring look-ahead probes that hands "
                         "control to the rough policy (default STEP_DZ, 0.04)")
parser.add_argument("--torch-threads", type=int, default=0,
                    help="torch intra-op threads for the policy networks (they run on CPU inside the physics "
                         "callback, next to PhysX's CPU threads); 0 = torch's default (one per core)")
args, _unknown = parser.parse_known_args()

# Kit defaults to "portable" mode rooted in the Isaac Sim install (writes kit/cache, kit/logs, kit/data
# there). Point it at $WORK instead so the shared install stays untouched.
if "--portable-root" not in sys.argv:
    sys.argv += ["--portable-root", os.path.join(os.environ.get("WORK", os.getcwd()), "cache", "kit_portable")]

from isaacsim import SimulationApp  # noqa: E402

sim_config = {
    "headless": True,
    "active_gpu": args.gpu,
    "physics_gpu": args.gpu,
    "multi_gpu": False,
    "renderer": args.renderer,
    "width": 640,
    "height": 480,
    "anti_aliasing": 0,
    "extra_args": ["--/rtx/verifyDriverVersion/enabled=false"],
}
experience = ""
if args.stream:
    # Same Kit app as `isaacsim isaacsim.exp.full.streaming`: full UI, served over WebRTC
    # (TCP 49100 signaling + UDP 47998 media). Connect with the Isaac Sim WebRTC Streaming Client.
    import isaacsim as _isaacsim  # noqa: E402
    experience = os.path.join(os.path.dirname(_isaacsim.__file__), "apps", "isaacsim.exp.full.streaming.kit")
    sim_config.update({"hide_ui": False, "width": 1280, "height": 720})
    sim_config["extra_args"] += [
        "--/exts/omni.kit.livestream.app/primaryStream/signalPort=49100",
        "--/exts/omni.kit.livestream.app/primaryStream/streamPort=47998",
    ]
    if args.public_ip:
        sim_config["extra_args"].append(f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={args.public_ip}")

simulation_app = SimulationApp(sim_config, experience=experience)

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel  # noqa: E402

from sim_core import (GO2_ACTION_SCALE, GO2_DEFAULT_Q, GO2_JOINTS, GO2_KD, GO2_KP, GO2_MAX_EFFORT,  # noqa: E402
                      ChaseRig, GaitShaper, GaitShaperParams, MetricsTracker, PedestrianPath, ReactiveWalker,
                      RouteCarrot, RouteTracker, YieldParams, curb_probe_layout, go2_observation, go2_policy_input, ground_height,
                      is_fallen, load_scenario, write_metrics)

PHYSICS_DT = 1.0 / 200.0      # Go2 policy training rate
RENDER_DT = 1.0 / 50.0        # target only; each Kit update advances 1/60 s sim time (physics stays 200 Hz).
                              # The episode loop only updates Kit when a frame is needed (see main()).
ASSETS = get_assets_root_path()
STAGE = None


def log(msg: str) -> None:
    print(f"[go2_sim] {msg}", flush=True)


def quat_wxyz_from_yaw(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def yaw_from_wxyz(q) -> float:
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def up_z_from_wxyz(q) -> float:
    w, x, y, z = [float(v) for v in q]
    return 1 - 2 * (x * x + y * y)


# =============================================================================== scene

def make_mdl_material(path: str, mdl_name: str, texture_scale: float | None = None,
                      category: str = "Masonry") -> UsdShade.Material | None:
    url = f"{ASSETS}/NVIDIA/Materials/Base/{category}/{mdl_name}.mdl"
    mat = UsdShade.Material.Define(STAGE, path)
    sh = UsdShade.Shader.Define(STAGE, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(url), "mdl")
    sh.SetSourceAssetSubIdentifier(mdl_name, "mdl")
    if texture_scale is not None:
        sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(texture_scale, texture_scale))
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
    return mat


def make_color_material(path: str, rgb, roughness: float = 0.7) -> UsdShade.Material:
    mat = UsdShade.Material.Define(STAGE, path)
    sh = UsdShade.Shader.Define(STAGE, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def bind(prim, mat) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def physics_material(path: str, static_f=1.0, dynamic_f=1.0, restitution=0.0) -> UsdShade.Material:
    mat = UsdShade.Material.Define(STAGE, path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(static_f)
    pm.CreateDynamicFrictionAttr().Set(dynamic_f)
    pm.CreateRestitutionAttr().Set(restitution)
    return mat


def add_box(path: str, center, size, yaw=0.0, color=(0.6, 0.6, 0.6), collide=True, mat=None):
    cube = UsdGeom.Cube.Define(STAGE, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    xf.AddRotateZOp().Set(math.degrees(yaw))
    xf.AddScaleOp().Set(Gf.Vec3f(float(size[0]), float(size[1]), float(size[2])))
    bind(cube.GetPrim(), mat or make_color_material(f"{path}_mat", color))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def add_cylinder(path: str, center, radius, height, color=(0.5, 0.5, 0.5), collide=True, z0=0.0):
    cyl = UsdGeom.Cylinder.Define(STAGE, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr("Z")
    xf = UsdGeom.Xformable(cyl)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(z0) + float(height) / 2))
    bind(cyl.GetPrim(), make_color_material(f"{path}_mat", color))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return cyl


def add_usd_obstacle(path: str, ob: dict, z0: float = 0.0) -> None:
    """Realistic prop (e.g. NVIDIA vegetation) auto-scaled to `target_height`, plus an invisible
    cylinder collider of `radius` (also what the metrics use, via sim_core.obstacle_distance)."""
    root = STAGE.DefinePrim(path, "Xform")
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(ob["pos"][0]), float(ob["pos"][1]), float(z0)))
    xf.AddRotateZOp().Set(float(ob.get("yaw_deg", 0.0)))
    vis = STAGE.DefinePrim(f"{path}/visual", "Xform")
    url = ob["usd"] if "://" in ob["usd"] else f"{ASSETS}/{ob['usd']}"
    vis.GetReferences().AddReference(url)
    scale_op = UsdGeom.Xformable(vis).AddScaleOp()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = bbox.ComputeWorldBound(vis).ComputeAlignedRange()
    height = rng.GetSize()[2] if not rng.IsEmpty() else 0.0
    k = float(ob.get("target_height", 1.2)) / height if height > 1e-6 else 1.0
    scale_op.Set(Gf.Vec3f(k, k, k))
    log(f"obstacle {path}: {ob['usd']} native height {height:.3f} -> scale {k:.4f}")
    col = UsdGeom.Cylinder.Define(STAGE, f"{path}/collider")
    col.CreateRadiusAttr(float(ob["radius"]))
    col.CreateHeightAttr(float(ob.get("target_height", 1.2)))
    col.CreateAxisAttr("Z")
    UsdGeom.Xformable(col).AddTranslateOp().Set(Gf.Vec3d(0, 0, float(ob.get("target_height", 1.2)) / 2))
    UsdGeom.Imageable(col).CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())


def set_transform(prim, t: dict) -> None:
    """sim_core.normalize_transform dict -> USD ops (translate, rotateXYZ, scale; = sim_core.transform_matrix)."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t["translate"]))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*t["rotate_xyz_deg"]))
    xf.AddScaleOp().Set(Gf.Vec3f(*t["scale"]))


def add_reference(path: str, url: str, prim_path: str | None = None):
    prim = STAGE.DefinePrim(path, "Xform")
    if prim_path:
        prim.GetReferences().AddReference(url, Sdf.Path(prim_path))
    else:
        prim.GetReferences().AddReference(url)
    return prim


def build_splat(scene: dict, friction) -> None:
    """Gaussian-splat scene: the USDZ (3DGRUT / NuRec export, rendered by RTX as a neural volume) under
    /World/splat, aligned by scene.transform. The splat has no collision, so physics gets an invisible
    collider mesh (scene.collider) and/or an invisible flat plane at scene.ground_z."""
    for f in (scene["usdz"], scene["collider"]):
        if f and "://" not in f and not os.path.exists(f):
            raise FileNotFoundError(f"splat scene file not found: {f}")
    splat = add_reference("/World/splat", scene["usdz"], scene.get("prim_path"))
    set_transform(splat, scene["transform"])
    # A NuRec stage.usdz may bring its own PhysicsScene (and cameras/lights): keep only ours.
    n_off = 0
    for prim in Usd.PrimRange(splat):
        if prim.IsA(UsdPhysics.Scene):
            prim.SetActive(False)
            n_off += 1
    log(f"splat: {scene['usdz']} (transform {scene['transform']}); {n_off} physics scene(s) inside deactivated")
    if scene["collider"]:
        col = add_reference("/World/splat_collider", scene["collider"])
        set_transform(col, scene["collider_transform"])
        n = 0
        for prim in Usd.PrimRange(col):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")  # static triangle mesh
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction, materialPurpose="physics")
                n += 1
        UsdGeom.Imageable(col).MakeInvisible()
        if n == 0:
            raise RuntimeError(f"collider {scene['collider']} has no UsdGeom.Mesh prims")
        log(f"splat collider: {scene['collider']} ({n} meshes, invisible)")
    if scene["ground_plane"] or not scene["collider"]:
        g, z = float(scene["ground_size"]), float(scene["ground_z"])
        plane = add_box("/World/ground", (0.0, 0.0, z - 0.05), (g, g, 0.1), collide=True)
        UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(friction, materialPurpose="physics")
        UsdGeom.Imageable(plane).MakeInvisible()


def build_scene(sc: dict) -> None:
    scene = sc["scene"]
    UsdGeom.SetStageUpAxis(STAGE, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(STAGE, 1.0)
    stage_utils.define_prim("/World", "Xform")
    stage_utils.define_prim("/World/PhysicsScene", "PhysicsScene")
    SimulationManager.set_physics_sim_device(args.physics_device)
    SimulationManager.setup_simulation(dt=PHYSICS_DT)
    if args.physics_device == "cpu":
        # One small articulation: CPU PhysX is ~4x faster per step than the GPU pipeline, as long as
        # results go to Fabric (what the renderer reads) instead of being written back to USD every
        # step. Measured: physics-only RTF 1.23 (GPU) -> 5.5 (CPU+Fabric); DECISIONS #28.
        SimulationManager.enable_fabric(True)
        settings = carb.settings.get_settings()
        for key in ("/physics/updateToUsd", "/physics/updateVelocitiesToUsd", "/physics/updateParticlesToUsd",
                    "/physics/updateResidualsToUsd"):
            settings.set_bool(key, False)

    friction = physics_material("/World/Looks/GroundPhysics", 1.0, 1.0, 0.0)  # matches Go2 training
    if scene["type"] == "splat":
        build_splat(scene, friction)
    else:  # "ground": bare grey floor for locomotion tests
        size = float(scene.get("size", 80.0))
        ground = add_box("/World/ground", (0, 0, -0.05), (size, size, 0.1), collide=True, color=(0.45, 0.45, 0.45))
        UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(friction, materialPurpose="physics")

    # raised terrain (--curb-probe): solid boxes standing on z = 0, textured like a curb
    blocks = sc.get("terrain_blocks", [])
    if blocks:
        curb_mat = make_mdl_material("/World/Looks/TerrainBlock", "Concrete_Rough", texture_scale=0.5)
        for i, b in enumerate(blocks):
            box = add_box(f"/World/terrain/block_{i}", ((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, b["h"] / 2),
                          (b["x1"] - b["x0"], b["y1"] - b["y0"], b["h"]), collide=True, mat=curb_mat)
            UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(friction, materialPurpose="physics")
        log(f"terrain: {len(blocks)} raised blocks, heights {sorted({round(b['h'], 3) for b in blocks})} m")

    gz = make_ground_fn(sc)

    # The splat carries its own (baked) lighting; these lights only shade the robot, people and props.
    sky = scene.get("sky")
    dome = UsdLux.DomeLight.Define(STAGE, "/World/Sky")
    dome.CreateIntensityAttr(float(scene.get("sky_intensity", 1200.0)))
    if sky:
        dome.CreateTextureFileAttr(f"{ASSETS}/NVIDIA/Assets/Skies/{sky}")
        dome.CreateTextureFormatAttr("latlong")
    sun = UsdLux.DistantLight.Define(STAGE, "/World/Sun")
    sun.CreateIntensityAttr(float(scene.get("sun_intensity", 2500.0)))
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-50, 20, 30))

    for i, ob in enumerate(sc.get("obstacles", [])):
        h = float(ob.get("height", 1.0))
        z0 = gz(ob["pos"])
        if ob.get("type", "box") == "usd":
            add_usd_obstacle(f"/World/obstacles/ob_{i}", ob, z0=z0)
        elif ob.get("type", "box") == "cylinder":
            add_cylinder(f"/World/obstacles/ob_{i}", ob["pos"], ob["radius"], h, color=ob.get("color", (0.7, 0.4, 0.2)),
                         z0=z0)
        else:
            add_box(f"/World/obstacles/ob_{i}", (ob["pos"][0], ob["pos"][1], z0 + h / 2),
                    (ob["size"][0], ob["size"][1], h), yaw=float(ob.get("yaw", 0.0)),
                    color=ob.get("color", (0.75, 0.45, 0.2)))

    # Goal marker (visual only)
    g = sc["goal"]
    marker = UsdGeom.Cylinder.Define(STAGE, "/World/goal_marker")
    marker.CreateRadiusAttr(0.3)
    marker.CreateHeightAttr(0.02)
    UsdGeom.Xformable(marker).AddTranslateOp().Set(Gf.Vec3d(g[0], g[1], gz(g) + 0.011))
    bind(marker.GetPrim(), make_color_material("/World/Looks/goal", (0.1, 0.8, 0.2), 0.4))


GROUND_HINT_ABOVE = 0.6  # hinted ground ray casts start this far above the hint (robot base / person's feet)


def make_ground_fn(sc: dict):
    """(xy, z_hint=None) -> height of the walkable ground: raised blocks (curb probe), else a downward
    ray-cast against the splat collider (only answers once physics is running; before that, and on a
    miss, scene.ground_z), else the flat floor at ground_z.

    The collider mesh of a scanned scene also holds trees, signs and benches, and the cast keeps the
    highest hit. Without a hint it starts at ground_z + ray_top, which on a sloped route can be 2 m+
    above the local ground, under a canopy. With z_hint (the robot's base height, or a pedestrian's
    last ground height) it starts GROUND_HINT_ABOVE above that instead. If that cast finds only the
    safety plane at ground_z (a hole in the scan mesh, or something that has dropped below the scene),
    the unhinted cast decides: a robot that fell through then sees the surface above it and counts as
    fallen, instead of walking on the hidden plane under the sidewalk."""
    blocks = sc.get("terrain_blocks", [])
    if blocks:
        return lambda xy, z_hint=None: ground_height(blocks, xy)
    scene = sc["scene"]
    base = float(scene.get("ground_z", 0.0))
    if scene["type"] != "splat" or not scene.get("collider"):
        return lambda xy, z_hint=None: base
    top = base + float(scene.get("ray_top", 3.0))

    def cast(xy, z0: float, length: float | None = None) -> float | None:
        from omni.physx import get_physx_scene_query_interface

        zs = []

        def report(hit) -> bool:
            if not str(hit.collision).startswith(("/World/Go2", "/World/obstacles")):
                p = hit.position
                zs.append(float(p.z if hasattr(p, "z") else p[2]))
            return True

        get_physx_scene_query_interface().raycast_all(carb.Float3(float(xy[0]), float(xy[1]), z0),
                                                      carb.Float3(0.0, 0.0, -1.0),
                                                      length if length is not None else z0 - base + 20.0, report)
        return max(zs) if zs else None

    def ground(xy, z_hint: float | None = None) -> float:
        try:
            # hinted: the ground is within ~2 m below; a short ray keeps the query cheap (it runs every
            # control tick against the whole scene mesh). A miss falls through to the full cast.
            z = (cast(xy, float(z_hint) + GROUND_HINT_ABOVE, GROUND_HINT_ABOVE + 2.0)
                 if z_hint is not None and z_hint > base else None)
            if z is None or z <= base + 0.02:
                z_top = cast(xy, top)
                if z_top is not None and (z is None or z_top > base + 0.02):
                    z = z_top
            return base if z is None else z
        except Exception:  # noqa: BLE001 - physics not loaded yet
            return base

    return ground


# =============================================================================== people

class Pedestrian:
    """Scripted pedestrian: kinematic motion along a polyline + looping walk-in-place animation.

    Default character is Isaac's `biped_demo` (textured human mannequin) because the bundled
    `People/Animations/*.skelanim.usd` clips are authored for its skeleton (81/81 joints match).
    The Reallusion characters (`F_Business_02`, ...) use a different rig (0 joints in common);
    Isaac animates those through runtime retargeting (omni.anim.retarget / IRA), which we don't
    use, so they would stay in T-pose. The biped asset is Y-up: an intermediate prim rotates it
    +90 deg about X; it then faces (rotZ - 90 deg), hence rotZ = heading + 90 deg.

    No physics collider: a kinematic RigidBody on the root makes PhysX own its transform and
    override the scripted motion (observed: pedestrians stuck at the origin). Collisions are
    counted geometrically (sim_core.MetricsTracker), as in the SocNav/ABot benchmarks.

    Walking pedestrians yield to the robot (sim_core.ReactiveWalker, scenario `pedestrian_yield`).
    Standing ones (a path shorter than 0.2 m, or a start delay past any episode) loop the idle clip
    instead of walking in place.
    """

    CHARACTERS = {"biped_demo": ("Isaac/People/Characters/biped_demo/biped_demo_meters.usd", True, 90.0)}

    def __init__(self, idx: int, cfg: dict, anim_urls: dict, ground=lambda xy, z_hint=None: 0.0,
                 yield_params: YieldParams | None = None):
        self.idx = idx
        self.ground = ground  # (xy, z_hint) -> walkable ground height
        self.path = PedestrianPath(cfg["path"], cfg.get("_speed", cfg.get("speed", 1.2)), cfg.get("mode", "pingpong"),
                                   cfg.get("_delay", cfg.get("start_delay", 0.0)))
        self.standing = self.path.length < 0.2 or self.path.delay >= 1.0e5
        self.walker = ReactiveWalker(self.path, yield_params)
        self.z: float | None = None  # last ground height, the hint for the next lookup
        walk_anim_url = anim_urls["idle" if self.standing else "walk"]
        self.anim_url = walk_anim_url
        self.root_path = f"/World/People/ped_{idx}"
        char = cfg.get("usd", "biped_demo")
        rel, y_up, self.yaw_offset = self.CHARACTERS.get(
            char, (char if "/" in char else f"Isaac/People/Characters/{char}/{char}.usd", False, -90.0))
        url = rel if "://" in rel else f"{ASSETS}/{rel}"
        root = STAGE.DefinePrim(self.root_path, "Xform")
        xf = UsdGeom.Xformable(root)
        xf.ClearXformOpOrder()
        self.t_op = xf.AddTranslateOp()
        self.r_op = xf.AddRotateZOp()
        upright = STAGE.DefinePrim(f"{self.root_path}/upright", "Xform")
        if y_up:
            UsdGeom.Xformable(upright).AddRotateXOp().Set(90.0)
        body = STAGE.DefinePrim(f"{self.root_path}/upright/body")
        body.GetReferences().AddReference(url)
        p0, h0, _ = self.path.state(0.0)
        self.z_floor = self.ground(p0)   # before physics: the scene's base height (ground_z)
        self.t_op.Set(Gf.Vec3d(float(p0[0]), float(p0[1]), self.z_floor))   # place before physics/rendering starts
        self.r_op.Set(math.degrees(h0) + self.yaw_offset)
        # Walk / idle animation: an untyped prim referencing the SkelAnimation, bound on the Skeleton
        # (binding on the SkelRoot does not animate in this Kit build - tested).
        self.anim_path = f"/World/PeopleAnims/anim_{idx}"
        self.anim_prim = STAGE.DefinePrim(self.anim_path)
        self.anim_prim.GetReferences().AddReference(walk_anim_url)
        self.anim_bound = False
        layer = Sdf.Layer.FindOrOpen(walk_anim_url)
        span = (layer.endTimeCode - layer.startTimeCode) / (layer.timeCodesPerSecond or 30.0) if layer else 0.0
        self.loop_s = span if span > 0.5 else 80.0 / 30.0
        self.loop_k = 0

    def bind_animation(self) -> bool:
        skels = [p for p in Usd.PrimRange(STAGE.GetPrimAtPath(self.root_path)) if p.IsA(UsdSkel.Skeleton)]
        if not skels or not self.anim_prim.IsA(UsdSkel.Animation):
            return False
        sk_joints = set(UsdSkel.Skeleton(skels[0]).GetJointsAttr().Get() or [])
        an_joints = set(UsdSkel.Animation(self.anim_prim).GetJointsAttr().Get() or [])
        if not sk_joints & an_joints:
            return False  # different rig: would need retargeting
        UsdSkel.BindingAPI.Apply(skels[0]).CreateAnimationSourceRel().SetTargets([Sdf.Path(self.anim_path)])
        self.anim_bound = True
        return True

    def step(self, t: float, robot_xy=None) -> np.ndarray:
        """Advance the walker to episode time t, reacting to the robot (no USD writes; every control
        tick, for metrics)."""
        return self.walker.step(t, robot_xy)[0]

    def update(self) -> np.ndarray:
        """Write the current pose (and keep the clip looping) on the stage; called before each render."""
        p, heading, _ = self.walker.state
        z = self.ground(p, self.z)
        if self.z is not None and self.z > self.z_floor + 0.02 and abs(z - self.z) > 0.5:
            z = self.z   # a gap in the scan mesh (or a canopy hit): keep the last height
        self.z = z
        self.t_op.Set(Gf.Vec3d(float(p[0]), float(p[1]), z))
        self.r_op.Set(math.degrees(heading) + self.yaw_offset)
        if self.anim_bound:
            # loop the clip: shift the reference's time offset at each loop boundary
            t_tl = omni.timeline.get_timeline_interface().get_current_time()
            k = int(t_tl // self.loop_s)
            if k != self.loop_k:
                self.loop_k = k
                refs = self.anim_prim.GetReferences()
                refs.ClearReferences()
                refs.AddReference(Sdf.Reference(self.anim_url, layerOffset=Sdf.LayerOffset(
                    offset=k * self.loop_s * STAGE.GetTimeCodesPerSecond())))
        return p


# =============================================================================== robot + sensors

CKPT_URLS = {  # Isaac Lab rsl_rl pretrained checkpoints (Isaac 6.0 asset bucket)
    "flat": "Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt",
    "rough": "Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Rough-Unitree-Go2-v0/checkpoint.pt",
}
# SidewalkBench's Go2 policy (TorchScript, 48-D Isaac Lab flat-task observation, same actions/actuators),
# from their MIT asset bundle huggingface.co/datasets/UCLA-VAIL/SidewalkBench-Assets.
SIDEWALKBENCH_POLICY_URL = ("https://huggingface.co/datasets/UCLA-VAIL/SidewalkBench-Assets/resolve/main/"
                            "robots/Go2/policy_flat.pt")


def load_sidewalkbench_actor():
    """$WORK/sim/policies/sidewalkbench/policy_flat.pt, downloaded on first use."""
    import urllib.request

    import torch

    local = os.path.join(os.environ.get("WORK", os.path.dirname(HERE)), "sim", "policies", "sidewalkbench",
                         "policy_flat.pt")
    if not os.path.exists(local):
        os.makedirs(os.path.dirname(local), exist_ok=True)
        log(f"downloading SidewalkBench Go2 policy -> {local}")
        urllib.request.urlretrieve(SIDEWALKBENCH_POLICY_URL, local + ".part")
        os.replace(local + ".part", local)
    net = torch.jit.load(local, map_location="cpu").eval()
    n_in = net.state_dict()["mlp.0.weight"].shape[1]
    if n_in != 48:
        raise RuntimeError(f"{local}: expected a 48-D input, got {n_in}")
    log(f"Go2 sidewalkbench policy loaded from {local}")
    return net, torch


def load_actor(kind: str):
    """Isaac Lab rsl_rl Go2 actor, ELU MLP: flat 48-128-128-128-12, rough 235-512-256-128-12 (48 + 187-D
    height scan). Layer sizes are read from the state dict. Loaded from
    $WORK/sim/policies/go2_<kind>_checkpoint.pt, else streamed from the Isaac 6.0 asset bucket.
    kind "sidewalkbench": SidewalkBench's TorchScript policy (load_sidewalkbench_actor)."""
    import io

    import torch

    if kind == "sidewalkbench":
        return load_sidewalkbench_actor()
    local = os.path.join(os.environ.get("WORK", os.path.dirname(HERE)), "sim", "policies", f"go2_{kind}_checkpoint.pt")
    if os.path.exists(local):
        src, blob = local, open(local, "rb").read()
    else:
        import omni.client

        src = f"{ASSETS.replace('/Isaac/6.2', '/Isaac/6.0')}/{CKPT_URLS[kind]}"
        res, _, content = omni.client.read_file(src)
        if res != omni.client.Result.OK:
            raise RuntimeError(f"could not read the Go2 {kind} checkpoint ({res}): {src}")
        blob = memoryview(content).tobytes()
    sd = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)["actor_state_dict"]
    mlp_sd = {k[len("mlp."):]: v for k, v in sd.items() if k.startswith("mlp.")}
    weights = [mlp_sd[f"{i}.weight"] for i in sorted({int(k.split(".")[0]) for k in mlp_sd})]
    layers = []
    for j, w in enumerate(weights):
        layers.append(torch.nn.Linear(w.shape[1], w.shape[0]))
        if j < len(weights) - 1:
            layers.append(torch.nn.ELU())
    mlp = torch.nn.Sequential(*layers)
    mlp.load_state_dict(mlp_sd)
    dims = [weights[0].shape[1]] + [w.shape[0] for w in weights]
    log(f"Go2 {kind}-terrain policy {'-'.join(map(str, dims))} loaded from {src}")
    return mlp.eval(), torch


# GaitShaper settings per locomotion policy (measured with --loco-sweep, docs/DECISIONS.md #7 / #27).
# flat policy, raw command -> achieved: vx 0.3 -> 0.11, 0.5 -> 0.41, 1.0 -> 1.00; yaw-only 0.6/1.0 rad/s
# from standstill -> no turn; arc (0.35 m/s, 1.0 rad/s) -> 0.27 m/s, 0.85 rad/s (~0.3 m radius).
# rough: not measured yet, starts from the flat settings (run --loco-sweep --policy rough).
# sidewalkbench (loco_sweep, demos/runs/loco_2259): vx 0.3 -> 0.25, 0.5 -> 0.44, 1.0 -> 0.92; yaw-only 0.6 -> 0.13,
# 1.0 -> 0.84 rad/s; arc (0.35 m/s, 1.0 rad/s) -> 0.30 m/s, 0.96 rad/s.
SHAPER_PARAMS = {
    "bundled": GaitShaperParams(),
    "flat": GaitShaperParams(v_walk_min=0.5, inplace_turn_vx=0.35),
    "rough": GaitShaperParams(v_walk_min=0.5, inplace_turn_vx=0.35),
    "sidewalkbench": GaitShaperParams(v_walk_min=0.3, inplace_turn_vx=0.35),
}
SHAPER_PARAMS["auto"] = SHAPER_PARAMS["sidewalkbench"]
# policy "auto": where the ground under or near the robot steps by more than STEP_DZ, use the rough policy.
# It steps down 5-18 cm curbs 6/6, sidewalkbench falls from 8 cm (curb probe --probe-down, DECISIONS #32).
STEP_PROBE_D = (-0.35, 0.0, 0.3, 0.55, 0.8)   # m along the heading (rear feet .. ahead)
STEP_DZ = 0.04                                # a 5 cm step already trips the upright policy
STEP_HOLD_S = 1.0                             # stay on the rough policy this long after the last step seen
SPAWN_Z = 0.42  # base height above the ground at (re)spawn; the robot drops onto its feet
RESPAWN_BACK_S = 2.0  # after a fall, respawn at an upright pose from at least this long before it


class Go2:
    """Unitree Go2 + frozen locomotion policy, stepped from the physics callback.

    policy="auto" (the default, DECISIONS #32): "sidewalkbench", handing over to "rough" while
    update_terrain sees a step under or just ahead of the robot.
    policy="sidewalkbench": SidewalkBench's Go2 flat-terrain TorchScript policy, same deployment as
    flat. Walks with the base at ~0.29 m.
    policy="flat": Isaac Lab's Isaac-Velocity-Flat-Unitree-Go2-v0 checkpoint, deployed
    here exactly as trained (48-D obs, 50 Hz, joint targets = default + 0.25 * action, PhysX PD
    drive Kp 25 / Kd 0.5 / 23.5 N*m). Walks with the base at ~0.25 m.
    policy="rough": Isaac-Velocity-Rough-Unitree-Go2-v0, same deployment; its 187-D height-scan
    input is fed zeros (the released network never learned to use it, sim_core.GO2_SCAN_DIM).
    Trained on stairs/boxes/rough ground, so it is the one to use with curbs.
    policy="bundled": Isaac Sim's RobotPolicyRunner + Samples/Policies/go2/physx_policy.pt. That
    network was trained blind on rough terrain (stairs/boxes) and walks crouched (base ~0.13 m).
    ground: xy -> walkable ground height, for spawning on raised terrain.
    """

    CONTROL_DECIMATION = 4  # 200 Hz physics / 50 Hz policy

    def __init__(self, sc: dict, policy: str = "flat", ground=lambda xy, z_hint=None: 0.0):
        from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec

        x, y, yaw = [float(v) for v in sc["robot"]["start"]]
        self.start = (x, y, yaw)
        self.policy_kind = policy
        self.own = policy in ("auto", "flat", "rough", "sidewalkbench")   # stepped by this class
        self.active = "sidewalkbench" if policy == "auto" else policy    # the network acting right now
        self.rough_until = -math.inf
        self._next_terrain = -math.inf
        self.rough_ticks = self.ticks = 0
        self.ground = ground
        # physics isn't running yet, so a splat collider can't be ray-cast: robot.start_z gives the
        # ground height under the start when it isn't scene.ground_z
        z0 = float(sc["robot"]["start_z"]) if sc["robot"].get("start_z") is not None else ground((x, y))
        self.runner = RobotPolicyRunner(get_go2_spec(), prim_path="/World/Go2",
                                        position=[x, y, z0 + SPAWN_Z], orientation=quat_wxyz_from_yaw(yaw))
        self.runner.spawn()  # robot USD only; with flat/rough the runner never initialises/steps
        self.cmd = np.zeros(3, dtype=np.float32)   # raw policy command
        self.shaper = GaitShaper(SHAPER_PARAMS[policy])  # desired body velocity -> policy command
        self.ready = False
        self.failed = False
        self.physics_steps = 0
        self.safe_pose = (x, y, yaw)
        self._cache_step = -1
        self._cache = None
        if self.own:
            if policy == "auto":
                self.actors = {k: load_actor(k)[0] for k in ("sidewalkbench", "rough")}
                import torch

                self.torch = torch
            else:
                self.actor, self.torch = load_actor(policy)
                self.actors = {policy: self.actor}
            self.last_action = np.zeros(12, dtype=np.float32)
            self._author_drives()
            self._author_body_props()

    @property
    def art(self):
        return self.runner.articulation

    def _author_drives(self) -> None:
        """Trained PD gains on the USD joint drives before play (angular drive units are per degree)."""
        kp, kd = GO2_KP, GO2_KD
        n = 0
        for prim in Usd.PrimRange(STAGE.GetPrimAtPath("/World/Go2")):
            if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in GO2_JOINTS:
                d = UsdPhysics.DriveAPI.Apply(prim, "angular")
                d.CreateTypeAttr("force")
                d.CreateStiffnessAttr(kp * math.pi / 180.0)
                d.CreateDampingAttr(kd * math.pi / 180.0)
                d.CreateMaxForceAttr(GO2_MAX_EFFORT)
                n += 1
        if n != 12:
            raise RuntimeError(f"expected 12 Go2 leg joints, found {n}")

    def _author_body_props(self) -> None:
        """UNITREE_GO2_CFG's spawn properties, which Isaac Lab writes onto the asset at spawn: no self
        collisions, 4/0 solver iterations, no body damping, depenetration velocity 1 m/s."""
        from pxr import PhysxSchema

        n_art = n_body = 0
        for prim in Usd.PrimRange(STAGE.GetPrimAtPath("/World/Go2")):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                a = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                a.CreateEnabledSelfCollisionsAttr().Set(False)
                a.CreateSolverPositionIterationCountAttr().Set(4)
                a.CreateSolverVelocityIterationCountAttr().Set(0)
                n_art += 1
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                r = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                r.CreateLinearDampingAttr().Set(0.0)
                r.CreateAngularDampingAttr().Set(0.0)
                r.CreateMaxLinearVelocityAttr().Set(1000.0)
                r.CreateMaxAngularVelocityAttr().Set(1000.0)   # deg/s, as RigidBodyPropertiesCfg writes it
                r.CreateMaxDepenetrationVelocityAttr().Set(1.0)
                r.CreateRetainAccelerationsAttr().Set(False)
                n_body += 1
        log(f"Go2 physics props: {n_art} articulation root(s), {n_body} rigid bodies")

    # ------------------------------------------------------------------ state (raw tensor view: cheap)
    def _view(self):
        return self.art._physics_articulation_view  # one GPU->CPU copy per quantity, no re-wrapping

    def _read(self):
        if self._cache_step != self.physics_steps or self._cache is None:
            v = self._view()
            tf = v.get_root_transforms().numpy()[0].astype(np.float64)    # x y z qx qy qz qw
            vel = v.get_root_velocities().numpy()[0].astype(np.float64)   # world lin xyz, ang xyz
            q = v.get_dof_positions().numpy()[0].astype(np.float64)
            qd = v.get_dof_velocities().numpy()[0].astype(np.float64)
            self._cache, self._cache_step = (tf, vel, q, qd), self.physics_steps
        return self._cache

    def state(self):
        """(pos xyz, quat wxyz, world lin vel, world ang vel)"""
        tf, vel, _, _ = self._read()
        return tf[:3], np.array([tf[6], tf[3], tf[4], tf[5]]), vel[:3], vel[3:]

    def joints(self):
        _, _, q, qd = self._read()
        return self.art.dof_names, q, qd

    # ------------------------------------------------------------------ control
    def set_desired(self, v) -> None:
        """Desired body velocity [vx, vy, wz] -> policy command via the GaitShaper (uses the
        current measured body velocity for stuck detection; may re-init the policy runtime)."""
        _, q, lin, ang = self.state()
        yaw = yaw_from_wxyz(q)
        vx_b = lin[0] * math.cos(yaw) + lin[1] * math.sin(yaw)
        cmd, reinit = self.shaper.shape(SimulationManager.get_simulation_time(), v, (vx_b, ang[2]))
        if reinit:
            carb.log_warn("Go2 locomotion stuck: re-initialising policy runtime")
            self.reinit_policy()
        self.cmd[:] = cmd

    def update_terrain(self, t: float, pos, yaw: float, ground_now: float) -> None:
        """policy auto: ray-cast the ground at STEP_PROBE_D along the heading; a jump of more than STEP_DZ
        between neighbouring points (a step, not a slope: 5 % over 0.3 m is 1.5 cm) hands control to the
        rough policy for STEP_HOLD_S."""
        if self.policy_kind != "auto" or t < self._next_terrain:
            return
        self._next_terrain = t + 0.1   # 10 Hz: at 0.8 m/s that is 8 cm of the 0.8 m look-ahead
        c, s = math.cos(yaw), math.sin(yaw)
        zs = [ground_now if d == 0.0 else self.ground((pos[0] + d * c, pos[1] + d * s), float(pos[2]))
              for d in STEP_PROBE_D]
        if max(abs(b - a) for a, b in zip(zs, zs[1:])) > (args.step_dz or STEP_DZ):
            self.rough_until = t + STEP_HOLD_S
        want = "rough" if t < self.rough_until else "sidewalkbench"
        if want != self.active:
            log(f"t={t:.1f}s locomotion: {self.active} -> {want}")
            self.active = want

    def reinit_policy(self) -> None:
        if self.own:
            self.last_action[:] = 0.0
        else:
            self.runner.initialize()

    def _flat_init(self) -> None:
        a = self.art
        a.set_dof_gains([GO2_KP] * 12, [GO2_KD] * 12)
        a.set_dof_max_efforts([GO2_MAX_EFFORT] * 12)
        a.set_dof_positions(GO2_DEFAULT_Q.tolist())
        a.set_dof_velocities([0.0] * 12)
        a.set_dof_position_targets(GO2_DEFAULT_Q.tolist())
        if list(a.dof_names) != GO2_JOINTS:
            raise RuntimeError(f"Go2 DOF order {list(a.dof_names)} != policy order {GO2_JOINTS}")
        import warp as wp

        self._wp = wp
        self._idx = wp.array([0], dtype=wp.int32, device=self._view().get_dof_positions().device)

    def _flat_control(self) -> None:
        tf, vel, q, qd = self._read()
        obs = go2_policy_input(go2_observation(tf[3:7], vel[:3], vel[3:], self.cmd, q, qd, self.last_action),
                               self.active)
        with self.torch.no_grad():
            act = self.actors[self.active](self.torch.from_numpy(obs)[None])[0].numpy().astype(np.float32)
        self.ticks += 1
        self.rough_ticks += self.active == "rough"
        self.last_action = act
        tgt = self._wp.array((GO2_DEFAULT_Q + GO2_ACTION_SCALE * act)[None], dtype=self._wp.float32,
                             device=self._idx.device)
        self._view().set_dof_position_targets(tgt, self._idx)

    def on_physics(self, dt, _ctx):
        if self.failed:
            return
        # a physics step just ran: anything read before it (e.g. by the main loop, which reads
        # between steps at the same physics_steps count) is one step old
        self._cache = None
        try:
            if self.own:
                if not self.ready:
                    self._flat_init()
                    self.ready = True
                if self.physics_steps % self.CONTROL_DECIMATION == 0:
                    self._flat_control()
            elif not self.ready:
                self.runner.restart_from_default_state(self.cmd.tolist())
                self.ready = True
            else:
                self.runner.step(dt, self.cmd.tolist())
            self.physics_steps += 1
        except Exception as exc:  # noqa: BLE001 - never raise from a physics callback
            self.failed = True
            carb.log_error(f"Go2 policy step failed: {exc}")

    def respawn(self, ground_z: float | None = None):
        """Back to safe_pose, SPAWN_Z above ground_z (the ground measured there while the robot stood
        upright; a fresh ray cast can fall through a gap in a scan mesh, e.g. at a curb's edge)."""
        x, y, yaw = self.safe_pose
        z = (ground_z if ground_z is not None else self.ground((x, y))) + SPAWN_Z
        self.cmd[:] = 0
        self.shaper.reset()
        if self.own:
            a = self.art
            a.set_world_poses(positions=[[x, y, z]], orientations=[quat_wxyz_from_yaw(yaw)])
            a.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
            a.set_dof_positions(GO2_DEFAULT_Q.tolist())
            a.set_dof_velocities([0.0] * 12)
            a.set_dof_position_targets(GO2_DEFAULT_Q.tolist())
            self.last_action[:] = 0.0
            self._cache = None
        else:
            self.art.set_default_state(positions=[[x, y, z]], orientations=[quat_wxyz_from_yaw(yaw)])
            self.runner.reset()


def make_head_camera(cam_cfg: dict):
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    w, h = int(cam_cfg["width"]), int(cam_cfg["height"])
    hfov = math.radians(float(cam_cfg["hfov_deg"]))
    ha = 20.955
    focal = ha / (2 * math.tan(hfov / 2))
    path = "/World/Go2/base/head_cam"
    ucam = UsdGeom.Camera.Define(STAGE, path)
    ucam.CreateFocalLengthAttr(focal)
    ucam.CreateHorizontalApertureAttr(ha)
    ucam.CreateVerticalApertureAttr(ha * h / w)
    ucam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 300.0))
    xf = UsdGeom.Xformable(ucam)
    xf.ClearXformOpOrder()
    mx, my, mz = [float(v) for v in cam_cfg["mount"]]
    xf.AddTranslateOp().Set(Gf.Vec3d(mx, my, mz))
    # camera -Z -> robot +X, camera +Y -> robot +Z, then pitch down about robot Y
    base_q = Gf.Quatd(0.5, 0.5, -0.5, -0.5)
    pitch = math.radians(float(cam_cfg.get("pitch_deg", 0.0)))
    pitch_q = Gf.Quatd(math.cos(pitch / 2), 0, math.sin(pitch / 2), 0)
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(pitch_q * base_q)
    cam = RtxCamera(path, reset_xform_op_properties=False)
    sensor = CameraSensor(cam, resolution=(h, w), annotators=["rgb"])
    fx = focal / ha * w
    intr = {"fx": fx, "fy": fx, "cx": w / 2, "cy": h / 2, "w": w, "h": h}
    return sensor, intr


def make_chase_camera(cfg: dict):
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    path = "/World/ChaseCam"
    ucam = UsdGeom.Camera.Define(STAGE, path)
    ucam.CreateFocalLengthAttr(float(cfg["focal_mm"]))
    ucam.CreateHorizontalApertureAttr(20.955)
    ucam.CreateVerticalApertureAttr(20.955 * cfg["height"] / cfg["width"])
    ucam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 500.0))
    xf = UsdGeom.Xformable(ucam)
    xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp()
    o_op = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    cam = RtxCamera(path, reset_xform_op_properties=False)
    sensor = CameraSensor(cam, resolution=(int(cfg["height"]), int(cfg["width"])), annotators=["rgb"])
    return sensor, t_op, o_op


def look_at_quat(eye: np.ndarray, target: np.ndarray) -> Gf.Quatd:
    """USD camera (-Z forward, +Y up) orientation looking from eye to target, world +Z up."""
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-9)
    right = np.cross(f, np.array([0.0, 0.0, 1.0]))
    right = right / (np.linalg.norm(right) + 1e-9)
    up = np.cross(right, f)
    # USD uses row vectors: row i of the rotation = camera axis i expressed in world.
    m = Gf.Matrix4d(right[0], right[1], right[2], 0.0,
                    up[0], up[1], up[2], 0.0,
                    -f[0], -f[1], -f[2], 0.0,
                    0.0, 0.0, 0.0, 1.0)
    return m.ExtractRotation().GetQuat()


def rgb_from(sensor) -> np.ndarray | None:
    data = sensor.get_data("rgb")
    arr = data[0] if isinstance(data, tuple) else data
    if arr is None:
        return None
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.size == 0:
        return None
    return np.ascontiguousarray(arr[..., :3].astype(np.uint8))


# =============================================================================== ROS I/O

class RosIO:
    def __init__(self, sc: dict, intr: dict, cam_cfg: dict):
        ext = omni.kit.app.get_app().get_extension_manager()
        ext.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
        simulation_app.update()
        import rclpy
        from geometry_msgs.msg import PoseArray, PoseStamped, TransformStamped, Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image, Imu, JointState
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage

        self.m = dict(PoseArray=PoseArray, PoseStamped=PoseStamped, TransformStamped=TransformStamped,
                      Odometry=Odometry, Clock=Clock, CameraInfo=CameraInfo, Image=Image, Imu=Imu,
                      JointState=JointState, String=String, TFMessage=TFMessage)
        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("go2_sim")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
        n = self.node
        self.pub_clock = n.create_publisher(Clock, "/clock", 10)
        self.pub_odom = n.create_publisher(Odometry, "/odom", 10)
        self.pub_tf = n.create_publisher(TFMessage, "/tf", 10)
        self.pub_tf_static = n.create_publisher(TFMessage, "/tf_static", latched)
        self.pub_js = n.create_publisher(JointState, "/joint_states", 10)
        self.pub_imu = n.create_publisher(Imu, "/imu", 10)
        self.pub_img = n.create_publisher(Image, "/camera/image_raw", sensor_qos)
        self.pub_info = n.create_publisher(CameraInfo, "/camera/camera_info", sensor_qos)
        self.pub_chase = n.create_publisher(Image, "/chase/image_raw", sensor_qos) if args.chase_live else None
        self.pub_goal = n.create_publisher(PoseStamped, "/goal_pose", latched)
        self.pub_peds = n.create_publisher(PoseArray, "/sim/pedestrians", 10)
        self.pub_episode = n.create_publisher(String, "/sim/episode", latched)
        self.cmd = np.zeros(3, dtype=np.float32)
        self.cmd_wall = 0.0
        self.latencies: list[float] = []
        n.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        n.create_subscription(String, "/socialnav/status", self._on_status, 10)
        self.intr = intr
        self.cam_cfg = cam_cfg
        self._prev_lin = None
        self._prev_t = None
        self._publish_static_tf()

    def _on_cmd(self, msg) -> None:
        self.cmd[:] = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.cmd_wall = time.monotonic()

    def _on_status(self, msg) -> None:
        try:
            d = json.loads(msg.data)
            self.latencies.extend(float(v) for v in d.get("latencies_ms", []))
        except (ValueError, TypeError):
            pass

    def command(self, timeout: float) -> np.ndarray:
        if time.monotonic() - self.cmd_wall > timeout:
            return np.zeros(3, dtype=np.float32)
        return self.cmd.copy()

    def stamp(self, t: float):
        from builtin_interfaces.msg import Time

        st = Time()
        st.sec = int(t)
        st.nanosec = int(round((t - int(t)) * 1e9)) % 1_000_000_000
        return st

    def _tf(self, parent, child, xyz, q_xyzw, st):
        tf = self.m["TransformStamped"]()
        tf.header.stamp = st
        tf.header.frame_id = parent
        tf.child_frame_id = child
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, xyz)
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = map(float, q_xyzw)
        return tf

    def _publish_static_tf(self):
        mx, my, mz = [float(v) for v in self.cam_cfg["mount"]]
        pitch = math.radians(float(self.cam_cfg.get("pitch_deg", 0.0)))
        st = self.stamp(0.0)
        link = self._tf("base_link", "camera_link", (mx, my, mz), (0, math.sin(pitch / 2), 0, math.cos(pitch / 2)), st)
        # REP-103 optical frame: z forward, x right, y down
        optical = self._tf("camera_link", "camera_optical_frame", (0, 0, 0), (-0.5, 0.5, -0.5, 0.5), st)
        self.pub_tf_static.publish(self.m["TFMessage"](transforms=[link, optical]))

    def publish_clock(self, t: float):
        msg = self.m["Clock"]()
        msg.clock = self.stamp(t)
        self.pub_clock.publish(msg)

    def publish_state(self, t, pos, quat_wxyz, lin_w, ang_w, joints):
        st = self.stamp(t)
        w, x, y, z = quat_wxyz
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        lin_b, ang_b = R.T @ lin_w, R.T @ ang_w
        od = self.m["Odometry"]()
        od.header.stamp = st
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        p = od.pose.pose
        p.position.x, p.position.y, p.position.z = map(float, pos)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = float(x), float(y), float(z), float(w)
        tw = od.twist.twist
        tw.linear.x, tw.linear.y, tw.linear.z = map(float, lin_b)
        tw.angular.x, tw.angular.y, tw.angular.z = map(float, ang_b)
        self.pub_odom.publish(od)
        self.pub_tf.publish(self.m["TFMessage"](transforms=[self._tf("odom", "base_link", pos, (x, y, z, w), st)]))
        imu = self.m["Imu"]()
        imu.header.stamp = st
        imu.header.frame_id = "base_link"
        imu.orientation = p.orientation
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, ang_b)
        acc_w = np.zeros(3) if self._prev_lin is None or t <= self._prev_t else (lin_w - self._prev_lin) / (t - self._prev_t)
        acc_b = R.T @ (acc_w + np.array([0, 0, 9.81]))
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, acc_b)
        self._prev_lin, self._prev_t = lin_w.copy(), t
        self.pub_imu.publish(imu)
        names, q, qd = joints
        js = self.m["JointState"]()
        js.header.stamp = st
        js.name = list(names)
        js.position = [float(v) for v in q]
        js.velocity = [float(v) for v in qd]
        self.pub_js.publish(js)

    def publish_image(self, t, rgb):
        st = self.stamp(t)
        img = self.m["Image"]()
        img.header.stamp = st
        img.header.frame_id = "camera_optical_frame"
        img.height, img.width = rgb.shape[:2]
        img.encoding = "rgb8"
        img.step = rgb.shape[1] * 3
        img.data = rgb.tobytes()
        self.pub_img.publish(img)
        info = self.m["CameraInfo"]()
        info.header = img.header
        info.width, info.height = int(self.intr["w"]), int(self.intr["h"])
        fx, fy, cx, cy = self.intr["fx"], self.intr["fy"], self.intr["cx"], self.intr["cy"]
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_info.publish(info)

    def publish_chase(self, t, rgb):
        img = self.m["Image"]()
        img.header.stamp = self.stamp(t)
        img.header.frame_id = "odom"  # third-person view, not rigidly attached to the robot
        img.height, img.width = rgb.shape[:2]
        img.encoding = "rgb8"
        img.step = rgb.shape[1] * 3
        img.data = rgb.tobytes()
        self.pub_chase.publish(img)

    def publish_goal(self, goal_xy):
        g = self.m["PoseStamped"]()
        g.header.frame_id = "odom"
        g.pose.position.x, g.pose.position.y = float(goal_xy[0]), float(goal_xy[1])
        g.pose.orientation.w = 1.0
        self.pub_goal.publish(g)

    def publish_peds(self, t, peds_xy):
        from geometry_msgs.msg import Pose

        pa = self.m["PoseArray"]()
        pa.header.stamp = self.stamp(t)
        pa.header.frame_id = "odom"
        for p in peds_xy:
            ps = Pose()
            ps.position.x, ps.position.y = float(p[0]), float(p[1])
            ps.orientation.w = 1.0
            pa.poses.append(ps)
        self.pub_peds.publish(pa)

    def publish_episode(self, d: dict):
        self.pub_episode.publish(self.m["String"](data=json.dumps(d)))

    def spin(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        try:
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


# =============================================================================== recording

class Recorder:
    def __init__(self, out_dir: str):
        from PIL import Image as PILImage

        self.PIL = PILImage
        self.dirs = {k: os.path.join(out_dir, "frames", k) for k in ("chase", "head")}
        for d in self.dirs.values():
            os.makedirs(d, exist_ok=True)
        self.n = {k: 0 for k in self.dirs}
        # sim time of every frame: scripts/make_videos.sh takes the frame rate and the offset between videos from it
        self.stamps = {k: open(os.path.join(d, "stamps.txt"), "w", buffering=1) for k, d in self.dirs.items()}

    def save(self, kind: str, rgb: np.ndarray, t: float):
        if rgb is None:
            return
        path = os.path.join(self.dirs[kind], f"{self.n[kind]:06d}.jpg")
        self.PIL.fromarray(rgb).save(path, quality=92 if args.hd else 88)
        self.stamps[kind].write(f"{t:.4f}\n")
        self.n[kind] += 1


# =============================================================================== main loop

def disable_default_viewport() -> None:
    """Headless Kit still renders its (invisible) UI viewport every update; turning it off saves
    ~15% of the frame time (sim/probe_gait.py). Our cameras are separate render products."""
    try:
        from omni.kit.viewport.utility import get_active_viewport

        vp = get_active_viewport()
        if vp is not None:
            vp.updates_enabled = False
            log("default viewport updates disabled (headless)")
    except Exception as exc:  # noqa: BLE001 - optional optimisation
        log(f"could not disable the default viewport: {exc}")


def render_preview(sc: dict, head, run_dir: str, update) -> None:
    """Scene check without ROS: an oblique overview of start->goal, a top-down map and the head
    camera image, written to <run_dir>/preview_*.png. preview_topdown.json maps top-down pixels to
    world x, y on the plane z = ground_z (for drawing `regions` polygons)."""
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from PIL import Image as PILImage

    start = np.array(sc["robot"]["start"][:2], dtype=float)
    goal = np.array(sc["goal"], dtype=float)
    mid = (start + goal) / 2
    span = max(14.0, float(np.linalg.norm(goal - start)))
    views = {  # oblique view from the north-west
        "overview": (np.array([mid[0] - 0.6 * span, mid[1] + 0.6 * span, 0.8 * span]), np.array([*mid, 0.0])),
        "topdown": (np.array([mid[0], mid[1] - 0.01, 2.2 * span]), np.array([*mid, 0.0])),
    }
    sensors = {}
    gz = float(sc["scene"].get("ground_z", 0.0))
    views = {k: (eye + [0, 0, gz], target + [0, 0, gz]) for k, (eye, target) in views.items()}
    for name, (eye, target) in views.items():
        path = f"/World/Preview_{name}"
        c = UsdGeom.Camera.Define(STAGE, path)
        c.CreateFocalLengthAttr(18.0)
        c.CreateHorizontalApertureAttr(20.955)
        c.CreateVerticalApertureAttr(20.955 * 720 / 1280)
        c.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
        xf = UsdGeom.Xformable(c)
        xf.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(look_at_quat(eye, target))
        sensors[name] = CameraSensor(RtxCamera(path, reset_xform_op_properties=False), resolution=(720, 1280),
                                     annotators=["rgb"])
    for _ in range(150):  # let materials/textures stream in and the robot settle
        update()
    for name, s in list(sensors.items()) + [("head", head)]:
        rgb = rgb_from(s)
        if rgb is not None:
            out = os.path.join(run_dir, f"preview_{name}.png")
            PILImage.fromarray(rgb).save(out)
            log(f"preview written: {out}")
    # top-down camera looks straight down with image up = world +y, right = +x (pinhole, 1280x720)
    eye = views["topdown"][0]
    f_px = 18.0 / 20.955 * 1280
    with open(os.path.join(run_dir, "preview_topdown.json"), "w") as fh:
        json.dump({"image": "preview_topdown.png", "width": 1280, "height": 720, "f_px": f_px,
                   "center_xy": [float(eye[0]), float(eye[1])], "height_above_ground_m": float(eye[2] - gz),
                   "x(u)": "center_x + (u - 640) * height_above_ground_m / f_px",
                   "y(v)": "center_y - (v - 360) * height_above_ground_m / f_px"}, fh, indent=2)


def configure_timeline():
    settings = carb.settings.get_settings()
    settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
    settings.set_bool("/app/player/useFixedTimeStepping", True)
    tl = omni.timeline.get_timeline_interface()
    tl.set_time_codes_per_second(60.0)  # 50 here invalidated the physics tensor view (tested)
    tl.set_target_framerate(1.0 / RENDER_DT)
    return tl


def gate2(go2: Go2, update, sim_time) -> dict:
    """Phase-2 locomotion self-test: stand 30 s, walk 10 m, turn in place."""
    res = {}

    def run(cmd, seconds):
        t_end = sim_time() + seconds
        zs, ups, yaws = [], [], []
        while sim_time() < t_end:
            go2.set_desired(cmd)  # every frame: the GaitShaper is stateful (pulses, stuck detection)
            update()
            pos, q, _, _ = go2.state()
            zs.append(pos[2])
            ups.append(up_z_from_wxyz(q))
            yaws.append(yaw_from_wxyz(q))
        run.yaw_total = float(np.degrees(np.unwrap(np.asarray(yaws))[-1] - np.unwrap(np.asarray(yaws))[0]))
        return np.asarray(zs), np.asarray(ups)

    p0, q0, _, _ = go2.state()
    zs, ups = run([0, 0, 0], 30.0)
    p1, q1, _, _ = go2.state()
    res["stand_30s"] = {"drift_m": float(np.linalg.norm(p1[:2] - p0[:2])), "min_z": float(zs.min()),
                        "mean_z": float(zs.mean()), "min_up": float(ups.min()), "fell": bool(is_fallen(zs.min(), ups.min()))}
    log(f"gate2 stand: {res['stand_30s']}")
    zs, ups = run([0.5, 0, 0], 22.0)
    p2, q2, _, _ = go2.state()
    d = p2[:2] - p1[:2]
    yaw1 = yaw_from_wxyz(q1)
    res["walk_0.5mps_22s"] = {"forward_m": float(d[0] * math.cos(yaw1) + d[1] * math.sin(yaw1)),
                              "lateral_m": float(-d[0] * math.sin(yaw1) + d[1] * math.cos(yaw1)),
                              "min_z": float(zs.min()), "mean_z": float(zs.mean()), "min_up": float(ups.min()),
                              "fell": bool(is_fallen(zs.min(), ups.min()))}
    log(f"gate2 walk: {res['walk_0.5mps_22s']}")
    zs, ups = run([0, 0, 0.6], 10.0)
    p3, q3, _, _ = go2.state()
    # 10 s at 0.6 rad/s = 344 deg nominal; report the accumulated (unwrapped) yaw from the samples
    res["turn_0.6radps_10s"] = {"yaw_total_deg": run.yaw_total, "nominal_deg": 343.8,
                                "drift_m": float(np.linalg.norm(p3[:2] - p2[:2])), "min_z": float(zs.min()),
                                "fell": bool(is_fallen(zs.min(), ups.min()))}
    log(f"gate2 turn: {res['turn_0.6radps_10s']}")
    zs, ups = run([0, 0, 0], 3.0)
    return res


SWEEP_CMDS = [[0, 0, 0.6], [0, 0, 1.0], [0, 0, -0.6], [0.3, 0, 0.6], [0.3, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [0, 0, 0]]
DIAG_CMDS = [[0.5, 0, 0], [0, 0, 0], [0.2, 0, 0], [0.5, 0, 0], "reinit", [0.5, 0, 0], [0, 0, 0],
             [0, 0, 1.0], [0, 0, 0], [0.5, 0, 0], [0, 0, 1.0], [0, 0, 0], [0.6, 0, 0], [0.45, 0, 0],
             [0.6, 0, -0.3], [0, 0, 0]]


def loco_sweep(go2: Go2, update, sim_time, cmds=SWEEP_CMDS, shaped=False) -> list[dict]:
    """Command tracking: for each [vx, vy, wz] hold 6 s, measure the last 4 s (body frame).
    shaped=True treats cmds as *desired* velocities passed through the GaitShaper."""
    out = []
    for c in cmds:
        if c == "reinit":  # reset controller/actuator runtime from the current state (no teleport)
            go2.reinit_policy()
            log("sweep: policy re-init")
            continue
        if not shaped:
            go2.cmd[:] = c
        t_end = sim_time() + 6.0
        samples = []
        while sim_time() < t_end:
            if shaped:
                go2.set_desired(c)  # every frame (stateful shaper)
            update()
            if t_end - sim_time() < 4.0:
                pos, q, lin, ang = go2.state()
                yaw = yaw_from_wxyz(q)
                vx = lin[0] * math.cos(yaw) + lin[1] * math.sin(yaw)
                vy = -lin[0] * math.sin(yaw) + lin[1] * math.cos(yaw)
                samples.append((vx, vy, ang[2], pos[2], up_z_from_wxyz(q)))
        s = np.asarray(samples)
        r = {"cmd": c, "vx": float(s[:, 0].mean()), "vy": float(s[:, 1].mean()), "wz": float(s[:, 2].mean()),
             "z": float(s[:, 3].mean()), "min_up": float(s[:, 4].min())}
        out.append(r)
        log(f"sweep cmd={c} -> vx={r['vx']:+.2f} vy={r['vy']:+.2f} wz={r['wz']:+.2f} z={r['z']:.3f} up={r['min_up']:.3f}")
    return out


def rpy_deg(q_wxyz) -> tuple[float, float]:
    """(roll, pitch) in degrees; pitch > 0 = nose down (REP-103, rotation about +y)."""
    w, x, y, z = [float(v) for v in q_wxyz]
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


POSTURE_PHASES = [("stand", 0.0, 5.0), ("walk_0.5", 0.5, 8.0), ("walk_0.8", 0.8, 8.0), ("walk_1.0", 1.0, 6.0),
                  ("stand_after", 0.0, 4.0)]


def posture(go2: Go2, update, sim_time, route: RouteTracker) -> dict:
    """Stand, then walk at 0.5 / 0.8 / 1.0 m/s through the GaitShaper, steering toward the scenario's
    route waypoints (the start heading alone can point off the sidewalk). Over the last 60 % of each
    phase: base height above the local ground, pitch and roll (mean, std), forward speed, falls."""
    x0, y0, _ = go2.start
    out = {}
    for name, v, dur in POSTURE_PHASES:
        t_end = sim_time() + dur
        t_meas = sim_time() + 0.4 * dur
        s = []
        while sim_time() < t_end:
            pos, q, lin, _ = go2.state()
            yaw = yaw_from_wxyz(q)
            route.update(pos[:2])
            d = route.target - pos[:2]
            err = math.atan2(math.sin(math.atan2(d[1], d[0]) - yaw), math.cos(math.atan2(d[1], d[0]) - yaw))
            go2.update_terrain(sim_time(), pos, yaw, go2.ground(pos[:2], float(pos[2])))
            go2.set_desired([v, 0.0, float(np.clip(1.5 * err, -0.6, 0.6)) if v > 0 else 0.0])
            update()
            if sim_time() >= t_meas:
                pos, q, lin, _ = go2.state()
                roll, pitch = rpy_deg(q)
                yaw = yaw_from_wxyz(q)
                s.append((pos[2] - go2.ground(pos[:2], float(pos[2])), pitch, roll,
                          lin[0] * math.cos(yaw) + lin[1] * math.sin(yaw), up_z_from_wxyz(q)))
        a = np.asarray(s)
        r = {"cmd_vx": v, "height_m": round(float(a[:, 0].mean()), 3), "height_min_m": round(float(a[:, 0].min()), 3),
             "pitch_deg": round(float(a[:, 1].mean()), 2), "pitch_std": round(float(a[:, 1].std()), 2),
             "roll_deg": round(float(a[:, 2].mean()), 2), "roll_std": round(float(a[:, 2].std()), 2),
             "vx": round(float(a[:, 3].mean()), 3), "fell": bool(is_fallen(a[:, 0].min(), a[:, 4].min()))}
        out[name] = r
        log(f"posture {name}: {r}")
    pos, _, _, _ = go2.state()
    out["distance_m"] = round(float(math.hypot(pos[0] - x0, pos[1] - y0)), 2)
    return out


PED_PROBE_SPOTS = [(1.5, 0.0), (2.5, 0.0), (4.0, 0.0), (2.5, 0.8), (2.5, -0.8), (4.0, 1.2), (4.0, -1.2)]


def ped_probe(go2: Go2, head, ped: Pedestrian, update, run_dir: str) -> None:
    """Head-camera images of the standing robot with no person (the person parked far away) and with
    the person at each PED_PROBE_SPOTS position, facing the robot."""
    from PIL import Image as PILImage

    out = os.path.join(run_dir, "ped_probe")
    os.makedirs(out, exist_ok=True)
    pos, q, _, _ = go2.state()
    yaw = yaw_from_wxyz(q)
    c, s = math.cos(yaw), math.sin(yaw)
    index = []
    spots = [None] + PED_PROBE_SPOTS
    for k, spot in enumerate(spots):
        if spot is None:
            p = pos[:2] + np.array([-200.0 * c, -200.0 * s])   # far behind the robot
        else:
            p = pos[:2] + np.array([c * spot[0] - s * spot[1], s * spot[0] + c * spot[1]])
        heading = math.atan2(pos[1] - p[1], pos[0] - p[0])
        ped.walker.state = (p, heading, False)
        ped.z = None
        for _ in range(2):
            ped.update()       # second call: hinted ground lookup from the first
        for _ in range(20):    # let the idle clip and the renderer settle
            go2.set_desired([0.0, 0.0, 0.0])
            update()
        rgb = rgb_from(head)
        name = f"{k:02d}_none.png" if spot is None else f"{k:02d}_x{spot[0]:.1f}_y{spot[1]:+.1f}.png"
        PILImage.fromarray(rgb).save(os.path.join(out, name))
        index.append({"image": name, "ego_xy": None if spot is None else list(spot)})
        log(f"ped probe: {name}")
    with open(os.path.join(out, "index.json"), "w") as fh:
        json.dump({"robot_xy": [float(pos[0]), float(pos[1])], "robot_yaw": yaw, "shots": index},
                  fh, indent=2)


def curb_probe(go2: Go2, update, sim_time, trials: list[dict]) -> list[dict]:
    """Walk each trial (sim_core.curb_probe_layout): respawn at the start, stand 1.5 s, then walk at
    the trial speed (through the GaitShaper, with a heading hold so yaw drift doesn't steer the
    robot off the platform) until 1 m past the platform's far edge, a fall, or a timeout.
    up = got 1 m onto the platform, down = got 1 m past its far edge; both without falling."""
    out = []
    for tr in trials:
        x, y, yaw0 = tr["start"]
        if args.probe_down:   # on the platform, 3 m from its far edge (along the approach direction)
            dy = tr["y_down"] - 3.0 - y
            x, y = x + dy * math.cos(yaw0) / max(math.sin(yaw0), 1e-6), tr["y_down"] - 3.0
        go2.safe_pose = (x, y, yaw0)
        go2.respawn()
        t_end = sim_time() + 1.5
        while sim_time() < t_end:
            go2.set_desired([0.0, 0.0, 0.0])
            update()
        cos_a = max(math.cos(math.radians(tr["approach_deg"])), 0.3)
        dist = (tr["y_down"] - y + 1.0) / cos_a
        t0 = sim_time()
        t_end = t0 + 2.5 * dist / tr["speed"] + 4.0
        max_y, fell, fallen_since, t_up, t_down, min_rel_z = y, False, None, None, None, math.inf
        while sim_time() < t_end:
            pos, q, _, _ = go2.state()
            yaw = yaw_from_wxyz(q)
            err = math.atan2(math.sin(yaw0 - yaw), math.cos(yaw0 - yaw))
            go2.update_terrain(sim_time(), pos, yaw, go2.ground(pos[:2], float(pos[2])))
            go2.set_desired([tr["speed"], 0.0, float(np.clip(1.5 * err, -0.5, 0.5))])
            update()
            pos, q, _, _ = go2.state()
            rel_z = pos[2] - go2.ground(pos[:2], float(pos[2]))
            min_rel_z = min(min_rel_z, rel_z)
            max_y = max(max_y, float(pos[1]))
            if is_fallen(rel_z, up_z_from_wxyz(q)):
                fallen_since = fallen_since if fallen_since is not None else sim_time()
                if sim_time() - fallen_since > 0.5:
                    fell = True
                    break
            else:
                fallen_since = None
            if t_up is None and pos[1] > tr["y_up"] + 1.0:
                t_up = sim_time() - t0
            if pos[1] > tr["y_down"] + 1.0:
                t_down = sim_time() - t0
                break
        r = {**{k: tr[k] for k in ("h", "speed", "approach_deg")}, "up": t_up is not None or args.probe_down,
             "down": t_down is not None,
             "fell": fell, "t_up_s": t_up, "t_down_s": t_down, "max_y": round(max_y, 2),
             "min_base_above_ground": round(float(min_rel_z), 3)}
        out.append(r)
        log(f"curb h={r['h']:.2f} v={r['speed']:.2f} ang={r['approach_deg']:.0f}: up={r['up']} down={r['down']} "
            f"fell={fell} max_y={r['max_y']:.2f} min_z_rel={r['min_base_above_ground']:.3f}")
    for h in sorted({r["h"] for r in out}):
        rs = [r for r in out if r["h"] == h]
        log(f"curb h={h:.2f}: up {sum(r['up'] for r in rs)}/{len(rs)}, down {sum(r['down'] for r in rs)}/{len(rs)}, "
            f"falls {sum(r['fell'] for r in rs)}")
    return out


def main():
    global STAGE
    overrides = {}
    if args.goal is not None:
        overrides["goal"] = list(args.goal)
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.timeout is not None:
        overrides["timeout_s"] = args.timeout
    if args.hd:
        overrides["chase_camera"] = {"width": 1920, "height": 1080, "rate_hz": 30.0}
    if args.no_people:
        overrides["pedestrians"] = []
    sc = load_scenario(args.scenario, overrides)
    probe_trials = None
    if args.curb_probe:  # own test course: bare floor + one platform per height, no people or props
        blocks, probe_trials = curb_probe_layout(args.probe_heights, args.probe_speeds)
        sc.update({"name": "curb_probe", "scene": {"type": "ground", "size": 80.0, "sky": None},
                   "terrain_blocks": blocks, "obstacles": [], "pedestrians": [], "regions": None,
                   "robot": {"start": probe_trials[0]["start"]}, "goal": [0.0, 10.0]})
    uneven = bool(sc.get("terrain_blocks")) or bool(sc["scene"].get("collider"))
    # SidewalkBench's flat policy walks upright (0.29 m, ~0 deg) but falls stepping off curbs of 8 cm and
    # more; the rough policy crouches (0.11-0.15 m, 5-7 deg nose down) but steps off 18 cm curbs every time.
    # auto walks with the first and hands over to the second at steps. DECISIONS #32.
    policy = args.policy or sc.get("policy") or ("rough" if sc.get("terrain_blocks") else "auto")
    run_dir = args.run_dir or os.path.join(os.environ.get("WORK", "."), "demos", "runs", f"{sc['name']}_{int(time.time())}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "scenario_resolved.json"), "w") as fh:
        json.dump(sc, fh, indent=2)
    log(f"scenario={sc['name']} goal={sc['goal']} seed={sc['seed']} run_dir={run_dir} gpu={args.gpu}")

    stage_utils.create_new_stage()
    STAGE = omni.usd.get_context().get_stage()
    anims = {"walk": f"{ASSETS}/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd",
             "idle": f"{ASSETS}/Isaac/People/Animations/stand_idle_loop.skelanim.usd"}
    build_scene(sc)
    ground = make_ground_fn(sc)
    if uneven and policy in ("flat", "sidewalkbench"):
        log(f"note: {policy} policy on a collider mesh: it falls stepping off curbs; --policy auto doesn't (DECISIONS #32)")
    if args.torch_threads > 0:
        import torch

        torch.set_num_threads(args.torch_threads)
    go2 = Go2(sc, policy, ground)
    log(f"locomotion policy: {policy}")
    head, intr = make_head_camera(sc["camera"])
    need_chase = args.record or (args.chase_live and not args.no_ros)
    chase = make_chase_camera(sc["chase_camera"]) if need_chase else None
    chase_rig = ChaseRig(sc["chase_camera"]) if chase else None
    yield_params = YieldParams(**(sc.get("pedestrian_yield") or {}))
    if args.ped_probe:  # one standing person, moved around by ped_probe()
        x, y = sc["robot"]["start"][:2]
        sc["pedestrians"] = [{"path": [[x - 200.0, y], [x - 199.9, y]], "speed": 1.0, "mode": "once",
                              "start_delay": 1.0e6}]
    peds = [Pedestrian(i, p, anims, ground, yield_params) for i, p in enumerate(sc.get("pedestrians", []))]
    no_ros = (args.no_ros or args.gate2 or args.loco_sweep or args.diag or args.curb_probe or args.posture
              or args.ped_probe)
    ros = None if no_ros else RosIO(sc, intr, sc["camera"])
    rec = Recorder(run_dir) if args.record else None

    configure_timeline()
    cb = SimulationManager.register_callback(go2.on_physics, IsaacEvents.POST_PHYSICS_STEP)
    app_utils.play(commit=True)
    simulation_app.update()
    for ped in peds:
        if not ped.bind_animation():
            log(f"pedestrian {ped.idx}: walk animation not bound (character will glide)")

    sim_time = SimulationManager.get_simulation_time
    t_wall0 = time.time()

    def update():
        simulation_app.update()

    # warm-up: shader compile + let the robot settle standing
    t0 = time.time()
    while sim_time() < 1.0 and time.time() - t0 < 600:
        update()
    log(f"warm-up done in {time.time() - t0:.1f}s wall; physics steps/frame check: {go2.physics_steps / max(1, round(sim_time() / RENDER_DT)):.2f}")
    if not args.stream:
        disable_default_viewport()  # headless: the hidden UI viewport would otherwise render every frame

    if args.ped_probe:
        ped_probe(go2, head, peds[0], update, run_dir)
        with open(os.path.join(run_dir, "ped_probe", "camera.json"), "w") as fh:
            json.dump(sc["camera"], fh)
        log("PED PROBE DONE")
        simulation_app.close()
        return

    if args.preview:
        render_preview(sc, head, run_dir, update)
        simulation_app.close()
        return

    if args.diag or args.loco_sweep or args.gate2 or args.curb_probe or args.posture:
        def update():  # noqa: F811 - diagnostics need no images: one 50 Hz control tick of physics only
            SimulationManager.step(steps=Go2.CONTROL_DECIMATION)

    if args.posture:
        res = {"policy": policy, "scene": sc["name"],
               "phases": posture(go2, update, sim_time, RouteTracker(sc.get("route"), sc["goal"]))}
        with open(os.path.join(run_dir, f"posture_{policy}.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        log(f"POSTURE DONE {policy}")
        SimulationManager.deregister_callback(cb)
        simulation_app.close()
        return

    if args.curb_probe:
        res = {"policy": policy, "physics_device": args.physics_device,
               "trials": curb_probe(go2, update, sim_time, probe_trials)}
        with open(os.path.join(run_dir, f"curb_probe{'_down' if args.probe_down else ''}_{policy}.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        log("CURB PROBE DONE")
        SimulationManager.deregister_callback(cb)
        simulation_app.close()
        return
    if args.diag:
        res = loco_sweep(go2, update, sim_time, cmds=DIAG_CMDS)
        with open(os.path.join(run_dir, "loco_diag.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        log("SWEEP DONE")
        simulation_app.close()
        return
    if args.loco_sweep:
        # raw policy commands, then the same kind of requests through the GaitShaper
        desired = [[0.2, 0, 0], [0, 0, 0.6], [0, 0, 0], [0, 0, -0.4], [0.3, 0, 0], [0.5, 0, 0],
                   [0.4, 0, 0.3], [0, 0, 0]]
        res = {"raw": loco_sweep(go2, update, sim_time),
               "shaped": loco_sweep(go2, update, sim_time, cmds=desired, shaped=True),
               "shaper_reinits": go2.shaper.n_reinit, "shaper_pulses": go2.shaper.n_pulses}
        with open(os.path.join(run_dir, f"loco_sweep_{args.physics_device}.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        log(f"SWEEP DONE reinits={go2.shaper.n_reinit} pulses={go2.shaper.n_pulses}")
        SimulationManager.deregister_callback(cb)
        simulation_app.close()
        return

    if args.gate2:
        res = gate2(go2, update, sim_time)
        res["wall_s"] = time.time() - t_wall0
        res["sim_s"] = sim_time()
        res["rtf"] = res["sim_s"] / res["wall_s"]
        with open(os.path.join(run_dir, "gate2.json"), "w") as fh:
            json.dump(res, fh, indent=2)
        log(f"GATE2 RESULT {json.dumps(res)}")
        SimulationManager.deregister_callback(cb)
        simulation_app.close()
        return

    metrics = MetricsTracker(sc)
    cam_period = 1.0 / float(sc["camera"]["rate_hz"])
    rec_period = 1.0 / float(sc["chase_camera"]["rate_hz"])
    # Rendering is ~30 ms/frame and Kit renders every app update (60 Hz sim time) although the
    # cameras only need 10 Hz, so between renders physics runs unrendered in 50 Hz control ticks
    # (SimulationManager.step). RTF ~0.3 -> ~1 (docs/DECISIONS.md #28).
    render_hz = args.render_hz or (30.0 if args.stream else max(1.0 / cam_period, 1.0 / rec_period if chase else 0.0))
    render_period = 1.0 / render_hz
    tl = omni.timeline.get_timeline_interface()
    next_cam = next_rec = next_ep = next_render = 0.0
    t_chase_prev = sim_time()
    fallen_since = None
    ground_now = None
    next_ground = -math.inf
    last_respawn = -math.inf
    safe_hist: deque = deque(maxlen=120)   # (t, x, y, yaw, ground z): upright poses on the scene's surface, 2 Hz
    # with a collider mesh, the flat plane at ground_z is only a safety net: standing on it means the robot fell
    # through a gap
    plane_z = float(sc["scene"]["ground_z"]) if sc["scene"].get("collider") else None
    done_reason = None
    t_start = sim_time()
    route = RouteTracker(sc.get("route"), sc["goal"], float(sc.get("route_radius", 2.0)))
    # With a route, the published goal is a carrot route_lookahead metres ahead along it (0 = the next route
    # point, as before); route points are still logged as they're reached.
    lookahead = float(sc.get("route_lookahead", 4.0)) if sc.get("route") else 0.0
    carrot = RouteCarrot(go2.state()[0][:2], sc.get("route"), sc["goal"], lookahead) if lookahead > 0 else None
    goal_pub = carrot.update(go2.state()[0][:2]) if carrot else route.target
    next_goal_pub = 0.0
    if ros:
        ros.publish_goal(goal_pub)
    log(f"episode running (render {render_hz:.0f} Hz sim time, real-time cap {args.max_rtf or 'off'})")
    wall_ep0, sim_ep0 = time.time(), sim_time()
    eps = 0.5 * Go2.CONTROL_DECIMATION * PHYSICS_DT
    wall_split = {"render": 0.0, "physics": 0.0, "rtf_cap_sleep": 0.0}  # where the wall time goes
    while simulation_app.is_running():
        t_abs = sim_time()
        t = t_abs - t_start
        robot_xy = go2.state()[0][:2]
        peds_xy = [ped.step(t, robot_xy) for ped in peds]
        if ros:
            ros.spin()
            go2.set_desired(ros.command(args.cmd_timeout))
        w_tick = time.time()
        if t_abs >= next_render - eps:
            # fixed schedules (+ half-tick tolerance): the loop advances in 20 ms ticks, so a deadline
            # measured from the post-render time would skip every other frame
            next_render = max(next_render + render_period, t_abs + render_period - eps)
            cam_due = t_abs >= next_cam - eps
            rec_due = chase is not None and t_abs >= next_rec - eps
            if cam_due:
                next_cam = max(next_cam + cam_period, t_abs + cam_period - eps)
            if rec_due:
                next_rec = max(next_rec + rec_period, t_abs + rec_period - eps)
            for ped in peds:
                ped.update()
            if chase:
                p_now, q_now, _, _ = go2.state()
                eye, target = chase_rig.update(p_now[:2], yaw_from_wxyz(q_now), t_abs - t_chase_prev,
                                               ground_now if ground_now is not None else float(p_now[2]) - 0.3)
                t_chase_prev = t_abs
                chase[1].Set(Gf.Vec3d(*eye.tolist()))
                chase[2].Set(look_at_quat(eye, target))
            tl.set_current_time(t_abs)  # timeline = skeletal-animation clock; physics-only steps don't advance it
            update()                    # renders the current state (and steps ~1/60 s of physics)
            t_img = sim_time()
            if cam_due or rec_due:
                # RTX annotators hand back the *previous* render (measured: sim/probe_gait.py), so render
                # once more and read now: images show the state at t_img and are stamped with it.
                update()
                if cam_due:
                    rgb = rgb_from(head)
                    if rgb is not None:
                        if ros:
                            ros.publish_image(t_img, rgb)
                        if rec:
                            rec.save("head", rgb, t_img)
                    if ros:
                        ros.publish_peds(t_img, peds_xy)
                if rec_due:
                    chase_rgb = rgb_from(chase[0])
                    if chase_rgb is not None:
                        if rec:
                            rec.save("chase", chase_rgb, t_img)
                        if ros and ros.pub_chase:
                            ros.publish_chase(t_img, chase_rgb)
            wall_split["render"] += time.time() - w_tick
        else:
            SimulationManager.step(steps=Go2.CONTROL_DECIMATION)
            wall_split["physics"] += time.time() - w_tick
        if args.max_rtf > 0:  # never run faster than max_rtf x real time (SocialNav latency is wall-clock)
            ahead = (sim_time() - sim_ep0) / args.max_rtf - (time.time() - wall_ep0)
            if ahead > 0.002:
                time.sleep(ahead)
                wall_split["rtf_cap_sleep"] += ahead
        t_abs = sim_time()
        t = t_abs - t_start
        pos, quat, lin, ang = go2.state()
        yaw = yaw_from_wxyz(quat)
        if ros:
            ros.publish_clock(t_abs)
            ros.publish_state(t_abs, pos, quat, lin, ang, go2.joints())
        if route.update(pos[:2]):
            log(f"route: waypoint reached at t={t:.1f}s, next goal {route.target.tolist()}")
            if ros and carrot is None:
                ros.publish_goal(route.target)
        if carrot is not None and t_abs >= next_goal_pub - eps:   # 2 Hz
            next_goal_pub = t_abs + 0.5
            g = carrot.update(pos[:2])
            if ros and np.linalg.norm(g - goal_pub) > 0.1:
                goal_pub = g
                ros.publish_goal(goal_pub)
        # fall detection + respawn (ground lookups start just above the base, so trees and signs in a
        # scanned scene's collider don't count as the ground)
        if t_abs >= next_ground - eps:   # 10 Hz: ray casts against a scanned scene's mesh cost a few ms each
            next_ground = t_abs + 0.1
            ground_now = ground(pos[:2], float(pos[2]))
            go2.update_terrain(t_abs, pos, yaw, ground_now)
        if is_fallen(pos[2] - ground_now, up_z_from_wxyz(quat)):
            fallen_since = fallen_since if fallen_since is not None else t
            if t - fallen_since > 0.5:
                metrics.add_fall()
                # back to an upright pose on the scene's surface from >= RESPAWN_BACK_S before the fall (the
                # last one is often at the edge it fell from, e.g. a curb, where a scan mesh has gaps); newer
                # poses are dropped, so a repeated fall goes further back
                while len(safe_hist) > 1 and safe_hist[-1][0] > fallen_since - RESPAWN_BACK_S:
                    safe_hist.pop()
                if len(safe_hist) > 1 and t - last_respawn < 3.0:   # fell again right after a respawn there
                    safe_hist.pop()
                last_respawn = t
                _, sx, sy, syaw, sg = safe_hist[-1] if safe_hist else (0.0, *go2.start, None)
                # facing the current route target, as SidewalkBench's recovery faces along the route (the
                # old heading usually points back at whatever it fell off)
                syaw = math.atan2(route.target[1] - sy, route.target[0] - sx)
                go2.safe_pose = (sx, sy, syaw)
                log(f"fall #{metrics.m.falls} at t={t:.1f}s pos={np.round(pos, 2).tolist()}; respawning at "
                    f"{[round(sx, 2), round(sy, 2)]}")
                go2.respawn(sg)
                fallen_since = None
                next_ground = -math.inf   # look the ground up again right away at the new spot
        else:
            fallen_since = None
            on_surface = plane_z is None or ground_now > plane_z + 0.02
            if on_surface and (not safe_hist or t - safe_hist[-1][0] >= 0.5):
                safe_hist.append((t, float(pos[0]), float(pos[1]), yaw, ground_now))
        metrics.update(t, pos[:2], peds_xy)
        if ros and t_abs >= next_ep:
            next_ep = t_abs + 0.5
            ros.publish_episode({"t": t, "state": "running", "goal_dist": metrics.m.final_goal_dist_m,
                                 "collisions": metrics.m.collisions, "falls": metrics.m.falls})
        done_reason = metrics.done() or (None if time.time() - t_wall0 < args.max_wall else "wall_timeout")
        if go2.failed:
            done_reason = "policy_failed"
        if done_reason:
            break

    if ros:
        for ms in ros.latencies:
            metrics.add_latency(ms)
    m = metrics.finalize(done_reason or "app_closed", time.time() - t_wall0)
    m.extra["rtf_episode"] = round((sim_time() - sim_ep0) / max(time.time() - wall_ep0, 1e-6), 3)
    m.extra["render_hz"] = render_hz
    m.extra["policy"] = policy
    m.extra["torch_threads"] = args.torch_threads
    m.extra["step_dz"] = args.step_dz or STEP_DZ
    if policy == "auto":
        m.extra["rough_policy_frac"] = round(go2.rough_ticks / max(go2.ticks, 1), 3)
    m.extra["scene"] = sc["scene"]["type"] + (f" {os.path.basename(sc['scene']['usdz'])}" if sc["scene"].get("usdz") else "")
    ep_wall = max(time.time() - wall_ep0, 1e-6)
    m.extra["wall_split_s"] = {**{k: round(v, 1) for k, v in wall_split.items()},
                               "other": round(ep_wall - sum(wall_split.values()), 1)}
    m.extra["camera_frames"] = rec.n if rec else None
    log(f"wall time split (s): {m.extra['wall_split_s']} of {ep_wall:.1f}")
    write_metrics(m, run_dir, args.metrics_csv)
    surf = (f" walkable={m.walkable_frac:.2f} offpath={m.offpath_m:.1f}m entries={m.offpath_entries}"
            if m.walkable_frac is not None else "")
    log(f"EPISODE DONE reason={m.end_reason} success={m.success} t={m.sim_time_s:.1f}s "
        f"final_dist={m.final_goal_dist_m:.2f} collisions={m.collisions} falls={m.falls} "
        f"min_ped={m.min_ped_dist_m:.2f} rtf={m.extra['rtf_episode']:.2f}{surf}")
    if ros:
        ros.publish_episode({"t": m.sim_time_s, "state": "done", **m.to_dict()})
        for _ in range(20):
            ros.spin()
            update()
    if not args.exit_on_done:
        log("holding (no --exit-on-done); Ctrl-C to stop")
        while simulation_app.is_running():
            if ros:
                ros.spin()
                go2.cmd[:] = 0
            update()
    SimulationManager.deregister_callback(cb)
    if ros:
        ros.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
