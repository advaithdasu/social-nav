"""Gait + speed probe for the bundled Go2 policy (run with Isaac Sim's python, see scripts/run_probe.sh).

  --part gait   : drive params actually applied (gains, max efforts, drive types), joint angles vs the
                  policy's default pose, base height and joint efforts while standing / walking.
                  --max-effort X overrides the PhysX joint max force (N*m) to test torque saturation.
  --part speed  : wall-clock cost of one simulated second for different render strategies.

Writes JSON to --out.
"""

import argparse
import json
import math
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--part", default="gait", choices=["gait", "speed"])
parser.add_argument("--direct", action="store_true",
                    help="bypass RobotPolicyRunner: own 50 Hz obs/inference loop + PhysX PD drive (Kp 25, Kd 0.5)")
parser.add_argument("--policy", default="bundled", help="'bundled' (physx_policy.pt) or a path to an rsl_rl checkpoint")
parser.add_argument("--max-effort", type=float, default=None)
parser.add_argument("--only-stale", action="store_true", help="speed part: skip timing, only the staleness test")
parser.add_argument("--physics-device", default="cuda")
parser.add_argument("--cpu-fabric", action="store_true", help="with --physics-device cpu: fabric, no USD write-back")
parser.add_argument("--out", default=os.path.join(os.environ.get("WORK", "."), "logs", "probe_gait.json"))
args, _ = parser.parse_known_args()
if "--portable-root" not in sys.argv:
    sys.argv += ["--portable-root", os.path.join(os.environ.get("WORK", os.getcwd()), "cache", "kit_portable")]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False,
                     "renderer": "RaytracedLighting", "width": 640, "height": 480, "anti_aliasing": 0,
                     "extra_args": ["--/rtx/verifyDriverVersion/enabled=false"]})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402


def log(m):
    print(f"[probe_gait] {m}", flush=True)


stage_utils.create_new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage_utils.define_prim("/World", "Xform")
stage_utils.define_prim("/World/PhysicsScene", "PhysicsScene")
SimulationManager.set_physics_sim_device(args.physics_device)
SimulationManager.setup_simulation(dt=1.0 / 200.0)
if args.physics_device == "cpu" and args.cpu_fabric:  # CPU PhysX without per-step USD write-back
    SimulationManager.enable_fabric(True)
    _s = carb.settings.get_settings()
    _s.set_bool("/physics/updateToUsd", False)
    _s.set_bool("/physics/updateVelocitiesToUsd", False)
    _s.set_bool("/physics/updateParticlesToUsd", False)
    _s.set_bool("/physics/updateResidualsToUsd", False)
ground = UsdGeom.Cube.Define(stage, "/World/ground")
ground.CreateSizeAttr(1.0)
xf = UsdGeom.Xformable(ground)
xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
xf.AddScaleOp().Set(Gf.Vec3f(60, 60, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
pm = UsdShade.Material.Define(stage, "/World/Looks/phys")
api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
api.CreateStaticFrictionAttr().Set(1.0)
api.CreateDynamicFrictionAttr().Set(1.0)
UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(pm, materialPurpose="physics")
UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(1000.0)

from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec  # noqa: E402

runner = RobotPolicyRunner(get_go2_spec(), prim_path="/World/Go2", position=[0, 0, 0.42], orientation=[1, 0, 0, 0])
runner.spawn()
cmd = [0.0, 0.0, 0.0]
state = {"ready": False, "n": 0}
DEFAULT_Q = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], dtype=np.float32)
direct = {}


def _np(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def direct_init():
    import io

    import omni.client
    import torch
    from isaacsim.storage.native import get_assets_root_path

    if args.policy == "bundled":
        url = f"{get_assets_root_path()}/Isaac/Samples/Policies/go2/physx_policy.pt"
        res, _, content = omni.client.read_file(url)
        direct["policy"] = torch.jit.load(io.BytesIO(memoryview(content).tobytes()), map_location="cpu").eval()
    else:  # Isaac Lab rsl_rl Flat checkpoint (actor MLP 48-128-128-128-12, ELU)
        sd = torch.load(args.policy, map_location="cpu", weights_only=False)["actor_state_dict"]
        mlp = torch.nn.Sequential(torch.nn.Linear(48, 128), torch.nn.ELU(), torch.nn.Linear(128, 128), torch.nn.ELU(),
                                  torch.nn.Linear(128, 128), torch.nn.ELU(), torch.nn.Linear(128, 12))
        mlp.load_state_dict({k[len("mlp."):]: v for k, v in sd.items() if k.startswith("mlp.")})
        direct["policy"] = mlp.eval()
        res = args.policy
    direct["torch"] = torch
    a = runner.articulation
    n = len(a.dof_names)
    a.set_dof_drive_types(["force"] * n)
    a.set_dof_gains([25.0] * n, [0.5] * n)
    a.set_dof_max_efforts([23.5] * n)
    a.set_dof_positions(DEFAULT_Q.tolist())
    a.set_dof_velocities([0.0] * n)
    a.set_dof_position_targets(DEFAULT_Q.tolist())
    g = a.get_dof_gains()
    log(f"direct gains after set: K={_np(g[0])[0][:3]} D={_np(g[1])[0][:3]}")
    direct["last"] = np.zeros(12, dtype=np.float32)
    direct["tick"] = 0
    log(f"direct mode: policy loaded ({res}), dofs={list(a.dof_names)}")


def direct_step():
    a = runner.articulation
    if direct["tick"] % 4 == 0:
        view = a._physics_articulation_view  # raw tensor view: one copy per quantity, no warp re-wrapping
        tf = _np(view.get_root_transforms())[0].astype(np.float64)   # x y z qx qy qz qw
        vel = _np(view.get_root_velocities())[0].astype(np.float64)  # lin xyz, ang xyz (world)
        q = _np(view.get_dof_positions())[0]
        qd = _np(view.get_dof_velocities())[0]
        x, y, z, w = tf[3:7]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        obs = np.concatenate([R.T @ vel[:3], R.T @ vel[3:], R.T @ np.array([0, 0, -1.0]),
                              np.asarray(cmd, dtype=np.float64), q - DEFAULT_Q, qd,
                              direct["last"]]).astype(np.float32)
        torch = direct["torch"]
        with torch.no_grad():
            act = direct["policy"](torch.from_numpy(obs)[None])[0].numpy().astype(np.float32)
        direct["last"] = act
        if "tgt" not in direct:
            import warp as wp
            direct["wp"] = wp
            direct["idx"] = wp.array([0], dtype=wp.int32, device=view.get_dof_positions().device)
        wp = direct["wp"]
        tgt = wp.array((DEFAULT_Q + 0.25 * act)[None].astype(np.float32), dtype=wp.float32,
                       device=direct["idx"].device)
        direct["tgt"] = tgt
        view.set_dof_position_targets(tgt, direct["idx"])
    direct["tick"] += 1


def on_physics(dt, _ctx):
    if args.direct:
        if not state["ready"]:
            direct_init()
            state["ready"] = True
        direct_step()
    elif not state["ready"]:
        runner.restart_from_default_state(cmd)
        state["ready"] = True
    else:
        runner.step(dt, cmd)
    state["n"] += 1


settings = carb.settings.get_settings()
settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
settings.set_bool("/app/player/useFixedTimeStepping", True)
tl = omni.timeline.get_timeline_interface()
tl.set_time_codes_per_second(60.0)
tl.set_target_framerate(50.0)
if args.direct:  # author the trained PD gains on the USD drives too (angular drive units: per degree)
    from pxr import Usd  # noqa: E402

    n_j = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Go2")):
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName().endswith(("_hip_joint", "_thigh_joint", "_calf_joint")):
            d = UsdPhysics.DriveAPI.Apply(prim, "angular")
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(25.0 * math.pi / 180.0)
            d.CreateDampingAttr(0.5 * math.pi / 180.0)
            d.CreateMaxForceAttr(23.5)
            n_j += 1
    log(f"direct: authored USD drives on {n_j} joints")
cb = SimulationManager.register_callback(on_physics, IsaacEvents.POST_PHYSICS_STEP)
app_utils.play(commit=True)
app.update()
art = runner.articulation
sim_time = SimulationManager.get_simulation_time


def np_(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def base():
    pos, quat = art.get_world_poses()
    lin, ang = art.get_velocities()
    return np_(pos)[0], np_(quat)[0], np_(lin)[0], np_(ang)[0]


def run_for(seconds, step_fn):
    t_end = sim_time() + seconds
    zs, qs, eff = [], [], []
    while sim_time() < t_end:
        step_fn()
        p, _, _, _ = base()
        zs.append(float(p[2]))
        qs.append(np_(art.get_dof_positions())[0].copy())
        try:
            eff.append(np_(art.get_dof_projected_joint_forces())[0].copy())
        except Exception:  # noqa: BLE001
            pass
    return np.asarray(zs), np.asarray(qs), (np.asarray(eff) if eff else None)


out = {"args": vars(args)}
names = list(art.dof_names)

if args.part == "gait":
    for _ in range(5):
        app.update()
    gains = art.get_dof_gains()
    out["dof_names"] = names
    out["stiffness"] = np_(gains[0])[0].tolist()
    out["damping"] = np_(gains[1])[0].tolist()
    out["max_effort_before"] = np_(art.get_dof_max_efforts())[0].tolist()
    out["max_vel"] = np_(art.get_dof_max_velocities())[0].tolist()
    try:
        out["drive_types"] = [str(v) for v in np_(art.get_dof_drive_types())[0].tolist()]
    except Exception as exc:  # noqa: BLE001
        out["drive_types"] = repr(exc)
    out["link_mass_total"] = float(np_(art.get_link_masses())[0].sum())
    if args.max_effort is not None:
        art.set_dof_max_efforts([args.max_effort] * len(names))
        out["max_effort_after"] = np_(art.get_dof_max_efforts())[0].tolist()
    ec = runner.env_config
    try:
        out["default_pos"] = [float(v) for v in ec.joint_properties(names).default_positions]  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        out["default_pos"] = None
    phases = [("stand", [0, 0, 0], 4.0), ("slow02_from_stand", [0.2, 0, 0], 6.0), ("stand1", [0, 0, 0], 3.0),
              ("turn_inplace_08", [0, 0, 0.8], 6.0), ("walk05", [0.5, 0, 0], 6.0), ("walk10", [1.0, 0, 0], 6.0),
              ("walk10_turn05", [1.0, 0, 0.5], 6.0), ("stand2", [0, 0, 0], 3.0)]
    for name, c, secs in phases:
        cmd[:] = c
        p_start, q_start, _, _ = base()
        zs, qs, eff = run_for(secs, app.update)
        k = len(zs) // 2  # second half only (steady state)
        p0, q_end, _, _ = base()

        def yaw(q):
            w, x, y, z = [float(v) for v in q]
            return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        dyaw = (yaw(q_end) - yaw(q_start) + math.pi) % (2 * math.pi) - math.pi
        r = {"cmd": c, "dist_m": float(np.linalg.norm(p0[:2] - p_start[:2])), "dyaw_deg": math.degrees(dyaw),
             "z_mean": float(zs[k:].mean()), "z_min": float(zs[k:].min()), "z_max": float(zs[k:].max()),
             "q_mean": dict(zip(names, np.round(qs[k:].mean(0), 3).tolist()))}
        log(f"{name}: cmd={c} moved {r['dist_m']:.2f} m, yaw {r['dyaw_deg']:+.0f} deg in {secs:.0f}s")
        if eff is not None and len(eff):
            r["abs_effort_p95"] = dict(zip(names, np.round(np.percentile(np.abs(eff[k:]), 95, axis=0), 2).tolist()))
        out[name] = r
        log(f"{name}: z={r['z_mean']:.3f} [{r['z_min']:.3f},{r['z_max']:.3f}] pos={np.round(p0, 2).tolist()}")
        log(f"   q={r['q_mean']}")
        if "abs_effort_p95" in r:
            log(f"   |tau|p95={r['abs_effort_p95']}")
    log(f"gains K={out['stiffness'][:3]} D={out['damping'][:3]} maxF={out['max_effort_before'][:3]} "
        f"maxV={out['max_vel'][:3]} mass={out['link_mass_total']:.2f} drive={out['drive_types']}")
else:
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402

    def cam(path, pos, res):
        c = UsdGeom.Camera.Define(stage, path)
        c.CreateFocalLengthAttr(12.0)
        c.CreateHorizontalApertureAttr(20.955)
        UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(*pos))
        return CameraSensor(RtxCamera(path, reset_xform_op_properties=False), resolution=res, annotators=["rgb"])

    hc = UsdGeom.Camera.Define(stage, "/World/Go2/base/head_cam")
    hc.CreateFocalLengthAttr(10.48)
    hc.CreateHorizontalApertureAttr(20.955)
    hcx = UsdGeom.Xformable(hc)
    hcx.AddTranslateOp().Set(Gf.Vec3d(0.28, 0, 0.45))
    hcx.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(0.5, 0.5, -0.5, -0.5))  # -Z -> +X, +Y -> +Z
    head = CameraSensor(RtxCamera("/World/Go2/base/head_cam", reset_xform_op_properties=False),
                        resolution=(480, 640), annotators=["rgb"])
    chase = cam("/World/chase", (-4, 0, 2.5), (540, 960))
    for _ in range(60):
        app.update()
    cmd[:] = [0.5, 0, 0]
    results = {}
    if args.only_stale:
        def bench(*_a, **_k):  # noqa: F811 - skip timing in the staleness-only run
            return None

    def bench(label, fn, secs=8.0):
        t0s, w0, n0 = sim_time(), time.time(), state["n"]
        frames = 0
        while sim_time() - t0s < secs:
            frames += fn()
        w = time.time() - w0
        s = sim_time() - t0s
        results[label] = {"sim_s": s, "wall_s": w, "rtf": s / w, "renders": frames,
                          "physics_steps": state["n"] - n0, "z": float(base()[0][2])}
        log(f"{label}: rtf={s / w:.2f} sim={s:.1f}s wall={w:.1f}s renders={frames} steps={state['n'] - n0}")

    def kit_update():
        app.update()
        head.get_data("rgb")
        chase.get_data("rgb")
        return 1

    bench("A_kit_update_every_frame", kit_update)

    def make_decoupled(render_hz):
        k = int(round(200.0 / render_hz))

        def f():
            SimulationManager.step(steps=k - 1)
            app.update()  # renders + advances the remaining physics step(s)
            head.get_data("rgb")
            chase.get_data("rgb")
            return 1
        return f

    for hz in (20, 10):
        bench(f"B_physics_only_then_render_{hz}hz", make_decoupled(hz))

    def physics_only():
        SimulationManager.step(steps=20)
        return 0

    bench("C_physics_only", physics_only)

    log(f"walking check z={base()[0][2]:.3f} (should be ~0.25 if the fast-read policy loop is right)")
    import cProfile
    import pstats

    prof = cProfile.Profile()
    prof.enable()
    bench("E_profiled_physics_only", physics_only, secs=2.0)
    prof.disable()
    pstats.Stats(prof).sort_stats("tottime").print_stats(12)

    # hidden default viewport: does disabling it save render time?
    from omni.kit.viewport.utility import get_active_viewport  # noqa: E402

    vp = get_active_viewport()
    log(f"active viewport: {vp}")
    if vp is not None:
        vp.updates_enabled = False
        bench("F_render_10hz_viewport_off", make_decoupled(10))

    def head_only_10hz():
        SimulationManager.step(steps=19)
        app.update()
        head.get_data("rgb")
        return 1

    bench("G_head_cam_only_10hz_viewport_off", head_only_10hz)

    # staleness: put a big red slab in front of the head camera right before ONE update, read the image
    cmd[:] = [0, 0, 0]
    for _ in range(100):
        app.update()
    bp, bq, _, _ = base()
    yaw0 = math.atan2(2 * (bq[0] * bq[3] + bq[1] * bq[2]), 1 - 2 * (bq[2] ** 2 + bq[3] ** 2))
    slab = UsdGeom.Cube.Define(stage, "/World/stale_probe")
    slab.CreateSizeAttr(1.0)
    sx = UsdGeom.Xformable(slab)
    sx.AddTranslateOp().Set(Gf.Vec3d(float(bp[0] + 1.5 * math.cos(yaw0)), float(bp[1] + 1.5 * math.sin(yaw0)), 0.5))
    sx.AddRotateZOp().Set(float(math.degrees(yaw0)))
    sx.AddScaleOp().Set(Gf.Vec3f(0.05, 6, 3))
    red = UsdShade.Material.Define(stage, "/World/Looks/red")
    rsh = UsdShade.Shader.Define(stage, "/World/Looks/red/Shader")
    rsh.CreateIdAttr("UsdPreviewSurface")
    rsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 0))
    rsh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 0))
    red.CreateSurfaceOutput().ConnectToSource(rsh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(slab.GetPrim()).Bind(red)
    img_attr = UsdGeom.Imageable(slab)
    stale = []
    for trial in range(3):
        img_attr.MakeInvisible()
        for _ in range(4):
            app.update()
        img_attr.MakeVisible()
        reds = []
        for k in range(3):
            app.update()
            d = head.get_data("rgb")
            arr = _np(d[0] if isinstance(d, tuple) else d)
            arr = arr[0] if arr.ndim == 4 else arr
            c = arr[..., :3].reshape(-1, 3).mean(0).astype(int).tolist()  # mean RGB of the frame
            reds.append(c)
        stale.append(reds)
        log(f"staleness trial {trial}: center px after updates 1,2,3 = {reds}")
    out["staleness"] = stale
    out["speed"] = results

with open(args.out, "w") as fh:
    json.dump(out, fh, indent=2)
log(f"wrote {args.out}")
SimulationManager.deregister_callback(cb)
app.close()
