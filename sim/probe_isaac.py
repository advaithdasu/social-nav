"""Phase-1 probe: verifies the Isaac Sim 6.2 pieces this project relies on.

Run with Isaac Sim's python (see scripts/run_probe.sh). Prints PASS/FAIL per check
and writes a PNG from the head camera to $WORK/logs/probe/.

Checks: headless RTX render on the pinned GPU, CameraSensor rgb capture, bundled
rclpy (publish /clock + image), Go2 RobotPolicyRunner standing/walking, a
character USD + walk animation asset loading.
"""

import argparse
import os
import sys
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--out", default=os.path.join(os.environ.get("WORK", "."), "logs", "probe"))
parser.add_argument("--seconds", type=float, default=6.0)
args, _ = parser.parse_known_args()
os.makedirs(args.out, exist_ok=True)

# Kit defaults to "portable" mode rooted in the Isaac Sim install (writes kit/cache, kit/logs, kit/data
# there). Point it at $WORK instead so the shared install stays untouched.
if "--portable-root" not in sys.argv:
    sys.argv += ["--portable-root", os.path.join(os.environ.get("WORK", os.getcwd()), "cache", "kit_portable")]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp(
    {
        "headless": True,
        "active_gpu": args.gpu,
        "physics_gpu": args.gpu,
        "multi_gpu": False,
        "renderer": "RaytracedLighting",
        "width": 640,
        "height": 480,
        "extra_args": ["--/rtx/verifyDriverVersion/enabled=false"],
    }
)

results = {}


def check(name, fn):
    t0 = time.time()
    try:
        info = fn()
        results[name] = ("PASS", info)
    except Exception as exc:  # noqa: BLE001 - probe reports everything
        traceback.print_exc()
        results[name] = ("FAIL", repr(exc))
    print(f"[probe] {name}: {results[name][0]} ({time.time() - t0:.1f}s) {results[name][1]}", flush=True)


import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux  # noqa: E402

assets = get_assets_root_path()
print("[probe] assets root:", assets, flush=True)

state = {}


def build_stage():
    stage_utils.define_prim("/World/PhysicsScene", "PhysicsScene")
    SimulationManager.set_physics_sim_device("cpu")
    SimulationManager.set_physics_dt(0.005)
    stage_utils.add_reference_to_stage(
        usd_path=assets + "/Isaac/Environments/Grid/default_environment.usd", path="/World/ground"
    )
    stage = omni.usd.get_context().get_stage()
    light = UsdLux.DistantLight.Define(stage, "/World/sun")
    light.CreateIntensityAttr(3000.0)
    UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(800.0)
    return "ok"


def spawn_go2():
    from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec

    runner = RobotPolicyRunner(get_go2_spec(), prim_path="/World/Go2", position=[0, 0, 0.47])
    runner.spawn()
    state["runner"] = runner
    stage = omni.usd.get_context().get_stage()
    kids = [p.GetPath().pathString for p in stage.GetPrimAtPath("/World/Go2").GetChildren()]
    return f"children={kids[:12]}"


def make_camera():
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    stage = omni.usd.get_context().get_stage()
    base = "/World/Go2/base" if stage.GetPrimAtPath("/World/Go2/base").IsValid() else "/World/Go2"
    path = f"{base}/head_cam"
    ucam = UsdGeom.Camera.Define(stage, path)
    ucam.CreateFocalLengthAttr(10.5)
    ucam.CreateHorizontalApertureAttr(20.955)
    ucam.CreateVerticalApertureAttr(20.955 * 480 / 640)
    ucam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    xf = UsdGeom.Xformable(ucam)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(0.30, 0.0, 0.15))
    # USD camera looks down -Z with +Y up; rotate so it looks down robot +X with +Z up.
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.5, 0.5, -0.5, -0.5))
    cam = RtxCamera(path, reset_xform_op_properties=False)
    sensor = CameraSensor(cam, resolution=(480, 640), annotators=["rgb"])
    state["sensor"] = sensor
    state["cam"] = cam
    return f"camera under {base}"


def ros_setup():
    ext = omni.kit.app.get_app().get_extension_manager()
    ext.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    app.update()
    import rclpy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("sngo2_probe")
    state["node"] = node
    state["clock_pub"] = node.create_publisher(Clock, "/clock", 10)
    state["img_pub"] = node.create_publisher(Image, "/camera/image_raw", 2)
    return f"rclpy from {rclpy.__file__}, domain={os.environ.get('ROS_DOMAIN_ID')}"


def character():
    stage = omni.usd.get_context().get_stage()
    prim = stage_utils.add_reference_to_stage(
        usd_path=assets + "/Isaac/People/Characters/F_Business_02/F_Business_02.usd", path="/World/People/p0"
    )
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(3.0, 0.0, 0.0))
    anim = stage_utils.add_reference_to_stage(
        usd_path=assets + "/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd",
        path="/World/PeopleAnims/walk",
    )
    from pxr import UsdSkel

    skels = [p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton) and str(p.GetPath()).startswith("/World/People")]
    roots = [p for p in stage.Traverse() if p.IsA(UsdSkel.Root) and str(p.GetPath()).startswith("/World/People")]
    anims = [p for p in stage.Traverse() if p.IsA(UsdSkel.Animation) and str(p.GetPath()).startswith("/World/PeopleAnims")]
    under = [(str(p.GetPath()), p.GetTypeName()) for p in Usd.PrimRange(anim)][:6]
    skel_root = roots[0] if roots else None
    binding = None
    if skels and anims:
        UsdSkel.BindingAPI.Apply(skels[0]).CreateAnimationSourceRel().SetTargets([anims[0].GetPath()])
        binding = "bound walk anim to skeleton"
    return (f"skeletons={[str(s.GetPath()) for s in skels][:3]} roots={[str(r.GetPath()) for r in roots][:3]} "
            f"anims={[str(a.GetPath()) for a in anims][:3]} anim_tree={under} skel_root={skel_root} {binding}")


check("stage", build_stage)
check("go2_spawn", spawn_go2)
check("camera", make_camera)
check("rclpy", ros_setup)
check("character", character)


def run_and_walk():
    runner = state["runner"]
    app_utils.play(commit=True)
    app.update()
    runner.restart_from_default_state([0.0, 0.0, 0.0])
    cmd = {"v": np.zeros(3, dtype=np.float32)}

    def on_physics(step, ctx):
        runner.step(step, cmd["v"])

    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

    cb = SimulationManager.register_callback(on_physics, IsaacEvents.POST_PHYSICS_STEP)
    # Warm-up: the first frames compile shaders (minutes on a cold cache).
    t_w = time.time()
    for _ in range(30):
        app.update()
    print(f"[probe] warm-up 30 frames took {time.time() - t_w:.1f}s", flush=True)
    p0, _ = runner.articulation.get_world_poses()
    p0 = p0.numpy()[0].copy()
    t_wall = time.time()
    t_sim0 = SimulationManager.get_simulation_time()
    frames = 0
    t_stand = t_sim0 + args.seconds / 2
    while time.time() - t_wall < 300 and SimulationManager.get_simulation_time() < t_sim0 + args.seconds:
        if SimulationManager.get_simulation_time() > t_stand:
            cmd["v"] = np.array([0.5, 0.0, 0.0], dtype=np.float32)
        app.update()
        frames += 1
        if "clock_pub" in state:
            from rosgraph_msgs.msg import Clock

            msg = Clock()
            t = SimulationManager.get_simulation_time()
            msg.clock.sec = int(t)
            msg.clock.nanosec = int((t % 1) * 1e9)
            state["clock_pub"].publish(msg)
    SimulationManager.deregister_callback(cb)
    p1, _ = runner.articulation.get_world_poses()
    p1 = p1.numpy()[0]
    sim_t = SimulationManager.get_simulation_time() - t_sim0
    wall = time.time() - t_wall
    return (
        f"frames={frames} sim_t={sim_t:.2f}s wall={wall:.2f}s RTF={sim_t / wall:.2f} "
        f"start={np.round(p0, 3).tolist()} end={np.round(p1, 3).tolist()} base_z={p1[2]:.3f}"
    )


def grab_frame():
    sensor = state["sensor"]
    for _ in range(5):
        app.update()
    data = sensor.get_data("rgb")
    arr = data[0] if isinstance(data, tuple) else data
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    from PIL import Image as PILImage

    path = os.path.join(args.out, "head_cam.png")
    rgb = np.ascontiguousarray(arr[..., :3].astype(np.uint8))
    PILImage.fromarray(rgb).save(path)
    if "img_pub" in state:
        from sensor_msgs.msg import Image as RosImage

        msg = RosImage()
        msg.height, msg.width = rgb.shape[:2]
        msg.encoding, msg.step = "rgb8", rgb.shape[1] * 3
        msg.data = rgb.tobytes()
        state["img_pub"].publish(msg)
    return f"shape={arr.shape} dtype={arr.dtype} mean={arr[..., :3].mean():.1f} -> {path} (type {type(data)})"


check("run_walk", run_and_walk)
check("frame", grab_frame)

import torch  # noqa: E402

print("[probe] torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
print("[probe] SUMMARY")
for k, (status, info) in results.items():
    print(f"  {status}  {k}: {info}")
app.close()
