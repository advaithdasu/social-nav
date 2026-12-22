"""Simulates Spot walking down a scanned street with people on it (Isaac Sim 6.2, headless).

Loads the Gaussian splat and its collision mesh, runs the walking policy at 50 Hz, moves the pedestrians, and talks
to the navigation nodes over ROS 2:

  publishes   /clock, /odom, /camera/image_raw, /camera/camera_info, /goal_pose,
              /sim/pedestrians, /sim/corridor (sidewalk edges), /sim/clutter (map of things on the sidewalk)
  subscribes  /cmd_vel

Normally started by scripts/run_demo.sh, since it needs Isaac Sim's python and ROS libraries on the path.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import namedtuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", required=True, help="path to a scenario yaml")
parser.add_argument("--run-dir", required=True, help="where to write metrics.json and the recorded frames")
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--record", action="store_true", help="save chase camera frames")
parser.add_argument("--hd", action="store_true", help="record in 1080p at 30 fps instead of 960x540 at 10 fps (slower)")
parser.add_argument("--max-rtf", type=float, default=0.5,
                    help="run at most this many times real time. SocialNav takes the same wall-clock time either "
                         "way, so a slower sim means more decisions per simulated second")
args, _ = parser.parse_known_args()

# keep Isaac Sim's caches and logs in this repo instead of in its install folder
sys.argv += ["--portable-root", os.path.join(ROOT, "cache", "kit")]

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False,
                     "renderer": "RaytracedLighting", "anti_aliasing": 0,
                     "extra_args": ["--/rtx/verifyDriverVersion/enabled=false"]})

# these can only be imported once the app is running
import carb
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdSkel
from sidewalk import SidewalkMap
from sim_core import ChaseCamera, CommandWatchdog, Metrics, RouteCarrot, Walker, load_scenario, shape_command
from spot_policy import load_spot_policy

PHYSICS_DT = 1 / 500        # what Spot's policy was trained with
STEPS_PER_TICK = 10         # physics steps per control step, so 50 Hz
SPAWN_HEIGHT = 0.62
ROBOT = "/World/Robot"

# head camera, relative to Spot's body: about 0.74 m above the ground, tilted down a little
CAMERA_MOUNT = (0.5, 0.0, 0.2)
CAMERA_PITCH = math.radians(5)
CAMERA_SIZE = (640, 480)
CAMERA_HZ = 10.0

ASSETS = get_assets_root_path()
STAGE = None                # set in main()


def log(msg):
    print(f"[sim] {msg}", flush=True)


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


# ------------------------------------------------------------------ scene

def raycast(origin, direction, length):
    """Heights and distances of everything a ray hits, leaving out the robot."""
    from omni.physx import get_physx_scene_query_interface

    hits = []

    def report(hit):
        if not str(hit.collision).startswith(ROBOT):
            hits.append((float(hit.position[2]), float(hit.distance)))
        return True

    get_physx_scene_query_interface().raycast_all(carb.Float3(*map(float, origin)),
                                                  carb.Float3(*map(float, direction)), float(length), report)
    return hits


def first_hit(origin, direction, length):
    return min((dist for _, dist in raycast(origin, direction, length)), default=None)


class Ground:
    """Height of the ground, from rays cast down onto the collision mesh.

    The mesh also has trees and signs in it, so rays start just above the last known height (`near`). If that only
    finds the flat safety plane under the scene, there is a hole in the mesh and a ray from higher up decides.
    """

    def __init__(self, scene):
        self.plane = scene["ground_z"]
        self.top = scene["ground_z"] + scene["ray_top"]

    def _highest(self, xy, z, length):
        return max((height for height, _ in raycast((xy[0], xy[1], z), (0, 0, -1), length)), default=self.plane)

    def __call__(self, xy, near):
        z = self._highest(xy, near + 0.6, 2.6)
        if z <= self.plane + 0.02:
            z = self._highest(xy, self.top, self.top - self.plane + 20.0)
        return z


def build_scene(scene):
    UsdGeom.SetStageUpAxis(STAGE, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(STAGE, 1.0)
    stage_utils.define_prim("/World", "Xform")
    stage_utils.define_prim("/World/PhysicsScene", "PhysicsScene")

    # With a single robot, physics is about 4x faster on the CPU, as long as the results go straight to the
    # renderer (Fabric) and aren't written back to USD after every step.
    SimulationManager.set_physics_sim_device("cpu")
    SimulationManager.setup_simulation(dt=PHYSICS_DT)
    SimulationManager.enable_fabric(True)
    settings = carb.settings.get_settings()
    for key in ("updateToUsd", "updateVelocitiesToUsd", "updateParticlesToUsd", "updateResidualsToUsd"):
        settings.set_bool(f"/physics/{key}", False)

    friction = UsdShade.Material.Define(STAGE, "/World/Looks/Ground")
    material = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    material.CreateStaticFrictionAttr().Set(1.0)
    material.CreateDynamicFrictionAttr().Set(1.0)
    material.CreateRestitutionAttr().Set(0.0)

    def make_solid(prim):
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction, materialPurpose="physics")

    splat = STAGE.DefinePrim("/World/splat", "Xform")
    splat.GetReferences().AddReference(scene["usdz"])
    UsdGeom.Xformable(splat).ClearXformOpOrder()        # both files are already in world coordinates
    for prim in Usd.PrimRange(splat):
        if prim.IsA(UsdPhysics.Scene):
            prim.SetActive(False)       # there should only be one physics scene, ours

    # the splat is only an image, so the robot walks on an invisible mesh of the same place
    collider = STAGE.DefinePrim("/World/collider", "Xform")
    collider.GetReferences().AddReference(scene["collider"])
    UsdGeom.Xformable(collider).ClearXformOpOrder()
    for prim in Usd.PrimRange(collider):
        if prim.IsA(UsdGeom.Mesh):
            make_solid(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    UsdGeom.Imageable(collider).MakeInvisible()

    # a flat plane further down catches the robot if it falls through a hole in the mesh
    plane = UsdGeom.Cube.Define(STAGE, "/World/plane")
    plane.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(plane)
    xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, scene["ground_z"] - 0.05))
    xform.AddScaleOp().Set(Gf.Vec3f(400, 400, 0.1))
    make_solid(plane.GetPrim())
    UsdGeom.Imageable(plane).MakeInvisible()

    # the splat has its own lighting baked in, these only light the robot and the people
    UsdLux.DomeLight.Define(STAGE, "/World/Sky").CreateIntensityAttr(1000.0)
    sun = UsdLux.DistantLight.Define(STAGE, "/World/Sun")
    sun.CreateIntensityAttr(2000.0)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-50, 20, 30))


# ------------------------------------------------------------------ people

class Person:
    """An animated character that follows a Walker.

    They have no collision body, contacts are counted from distances instead. The walk and idle clips come from
    sim/retarget_people.py. Clip speed follows walking speed so the feet don't slide.
    """

    def __init__(self, idx, cfg, character, clips, ground, start_z):
        self.walker = Walker(cfg["path"], cfg["speed"], cfg["start_delay"])
        self.ground = ground
        self.z = start_z
        self.clips = clips
        self.files = {k: os.path.join(ROOT, "sim", "people", f"{character}_{k}.usda") for k in clips}
        self.clip = "idle" if self.walker.standing else "walk"
        self.phase = float(np.random.default_rng(1000 + idx).uniform(0, clips[self.clip]["loop_s"]))
        self.rate = 1.0
        self.speed = 0.0
        self.last = None            # (time, position) of the last update
        self.playing = None

        self.root = f"/World/People/person_{idx}"
        xform = UsdGeom.Xformable(STAGE.DefinePrim(self.root, "Xform"))
        self.move = xform.AddTranslateOp()
        self.turn = xform.AddRotateZOp()
        body = STAGE.DefinePrim(f"{self.root}/body")
        body.GetReferences().AddReference(f"{ASSETS}/Isaac/People/Characters/{character}/{character}.usd")
        self.anim = STAGE.DefinePrim(f"/World/Animations/person_{idx}")
        self.anim.GetReferences().AddReference(self.files[self.clip])

    def bind_animation(self):
        skeleton = next(p for p in Usd.PrimRange(STAGE.GetPrimAtPath(self.root)) if p.IsA(UsdSkel.Skeleton))
        UsdSkel.BindingAPI.Apply(skeleton).CreateAnimationSourceRel().SetTargets([self.anim.GetPath()])

    def draw(self, first=False):
        """Write the current pose to the stage. Called before each rendered frame."""
        xy = self.walker.xy
        z = self.ground(xy, self.z)
        if first or abs(z - self.z) < 0.5:      # a bigger jump is a hole in the mesh or a tree, not the ground
            self.z = z
        self.move.Set(Gf.Vec3d(float(xy[0]), float(xy[1]), self.z))
        self.turn.Set(math.degrees(self.walker.heading) + 90.0)     # the characters face -Y

        t = omni.timeline.get_timeline_interface().get_current_time()
        if self.last is not None and t > self.last[0] + 1e-6:
            dt = t - self.last[0]
            self.speed += min(1.0, dt / 0.3) * (float(np.linalg.norm(xy - self.last[1])) / dt - self.speed)
        self.last = (t, xy.copy())
        self._animate(t)

    def _animate(self, t):
        clip = self.clip
        if not self.walker.standing:
            if clip == "walk" and self.speed < 0.12:
                clip = "idle"
            elif clip == "idle" and self.speed > 0.3:
                clip = "walk"
        rate = 1.0 if clip == "idle" else float(np.clip(self.speed / self.clips["walk"]["speed_mps"], 0.55, 1.4))
        loop = self.clips[clip]["loop_s"]
        if clip != self.clip:
            self.clip, self.rate, self.phase = clip, rate, (-rate * t) % loop
        elif abs(rate - self.rate) > 0.1 * self.rate:
            self.phase = (self.phase + (self.rate - rate) * t) % loop     # change speed without a jump
            self.rate = rate

        n = int((self.phase + self.rate * t) // loop)
        if (self.clip, n, self.rate, self.phase) == self.playing:
            return
        self.playing = (self.clip, n, self.rate, self.phase)
        offset = STAGE.GetTimeCodesPerSecond() * (n * loop - self.phase) / self.rate
        refs = self.anim.GetReferences()
        refs.ClearReferences()
        refs.AddReference(Sdf.Reference(self.files[self.clip],
                                        layerOffset=Sdf.LayerOffset(offset=offset, scale=1.0 / self.rate)))


def add_people(sc, ground):
    index_file = os.path.join(ROOT, "sim", "people", "index.json")
    if not os.path.exists(index_file):
        sys.exit("no animated people yet, run sim/retarget_people.py first (see docs/setup.md)")
    with open(index_file) as f:
        index = json.load(f)
    # hand out the characters in random order, repeating once everyone has been used
    rng = np.random.default_rng(sc["seed"])
    order, chars = list(index["characters"]), []
    while len(chars) < len(sc["pedestrians"]):
        rng.shuffle(order)
        chars += order
    return [Person(i, p, chars[i], index["clips"], ground, sc["robot"]["start_z"])
            for i, p in enumerate(sc["pedestrians"])]


# ------------------------------------------------------------------ robot

State = namedtuple("State", "pos quat rot yaw lin_vel ang_vel")     # world frame, quat is x y z w


class Spot:
    """Spot and its walking policy, stepped from the physics callback."""

    def __init__(self, start, ground_z):
        from isaacsim.robot.policy.examples import RobotPolicyRunner, get_spot_spec

        x, y, yaw = start
        self.runner = RobotPolicyRunner(get_spot_spec(), prim_path=ROBOT, orientation=yaw_quat(yaw),
                                        position=[x, y, ground_z + SPAWN_HEIGHT])
        self.runner.spawn()
        self.policy = load_spot_policy(os.path.join(ROOT, "checkpoints", "spot_policy.pt"))
        self.cmd = [0.0, 0.0, 0.0]
        self.ready = False
        self.error = None

    def on_physics(self, dt, _context):
        if self.error:
            return
        try:
            if self.ready:
                self.runner.step(dt, self.cmd)
            else:
                self.runner.restart_from_default_state(self.cmd)
                self.runner._controller._model = self.policy    # swap in the symmetric policy
                self.ready = True
        except Exception as e:  # an exception can't leave a physics callback, so the main loop checks this
            self.error = e

    def state(self):
        view = self.runner.articulation._physics_articulation_view
        pose = view.get_root_transforms().numpy()[0].astype(float)
        vel = view.get_root_velocities().numpy()[0].astype(float)
        x, y, z, w = pose[3:7]
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return State(pose[:3], pose[3:7], rot, math.atan2(rot[1, 0], rot[0, 0]), vel[:3], vel[3:])


# ------------------------------------------------------------------ cameras

class Camera:
    def __init__(self, path, size, focal_mm, near):
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

        w, h = size
        cam = UsdGeom.Camera.Define(STAGE, path)
        cam.CreateFocalLengthAttr(focal_mm)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * h / w)
        cam.CreateClippingRangeAttr(Gf.Vec2f(near, 500.0))
        xform = UsdGeom.Xformable(cam)
        xform.ClearXformOpOrder()
        self.move = xform.AddTranslateOp()
        self.rotate = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        self.sensor = CameraSensor(RtxCamera(path, reset_xform_op_properties=False), resolution=(h, w),
                                   annotators=["rgb"])

    def look_at(self, eye, target):
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rot = Gf.Matrix4d(*right, 0, *up, 0, *(-forward), 0, 0, 0, 0, 1)
        self.move.Set(Gf.Vec3d(*map(float, eye)))
        self.rotate.Set(rot.ExtractRotation().GetQuat())

    def image(self):
        data = self.sensor.get_data("rgb")
        data = data[0] if isinstance(data, tuple) else data
        if data is None:
            return None
        rgb = np.asarray(data.numpy() if hasattr(data, "numpy") else data)
        if rgb.size == 0:
            return None
        rgb = rgb[0] if rgb.ndim == 4 else rgb
        return np.ascontiguousarray(rgb[..., :3].astype(np.uint8))


def make_head_camera():
    # 90 degrees field of view
    cam = Camera(f"{ROBOT}/body/head_camera", CAMERA_SIZE, focal_mm=20.955 / 2, near=0.05)
    cam.move.Set(Gf.Vec3d(*CAMERA_MOUNT))
    # USD cameras look along -Z with +Y up; turn that to look along the robot's +X, then tilt down
    level = Gf.Quatd(0.5, 0.5, -0.5, -0.5)
    tilt = Gf.Quatd(math.cos(CAMERA_PITCH / 2), 0, math.sin(CAMERA_PITCH / 2), 0)
    cam.rotate.Set(tilt * level)
    return cam


class Recorder:
    """Saves frames as JPEGs with their sim times. scripts/make_video.sh turns them into a video."""

    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.n = 0
        self.stamps = open(os.path.join(folder, "stamps.txt"), "w", buffering=1)

    def save(self, rgb, t):
        from PIL import Image

        Image.fromarray(rgb).save(os.path.join(self.folder, f"{self.n:06d}.jpg"), quality=92)
        self.stamps.write(f"{t:.4f}\n")
        self.n += 1


# ------------------------------------------------------------------ ROS

class Ros:
    def __init__(self):
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
        app.update()
        import rclpy
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import String

        self.Time, self.Pose, self.PoseArray, self.PoseStamped = Time, Pose, PoseArray, PoseStamped
        self.Odometry, self.Clock, self.CameraInfo, self.Image, self.String = Odometry, Clock, CameraInfo, Image, String

        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("spot_sim")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        pub = self.node.create_publisher
        self.clock = pub(Clock, "/clock", 10)
        self.odom = pub(Odometry, "/odom", 10)
        self.camera = pub(Image, "/camera/image_raw", 2)
        self.camera_info = pub(CameraInfo, "/camera/camera_info", 2)
        self.goal = pub(PoseStamped, "/goal_pose", latched)
        self.people = pub(PoseArray, "/sim/pedestrians", 10)
        self.corridor = pub(String, "/sim/corridor", latched)
        self.clutter = pub(String, "/sim/clutter", latched)

        self.watchdog = CommandWatchdog()
        self.t = 0.0
        self.received = 0
        self.node.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)

    def _on_cmd(self, msg):
        self.received += 1
        self.watchdog.receive(msg.linear.x, msg.angular.z, time.monotonic(), self.t)

    def command(self, t):
        """Handle all waiting messages and return the current (vx, wz)."""
        self.t = t
        for _ in range(20):
            before = self.received
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
            if self.received == before:
                break
        return self.watchdog.read(time.monotonic(), t)

    def stamp(self, t):
        return self.Time(sec=int(t), nanosec=int((t % 1.0) * 1e9))

    def _pose(self, xy):
        pose = self.Pose()
        pose.position.x, pose.position.y = float(xy[0]), float(xy[1])
        pose.orientation.w = 1.0
        return pose

    def publish_state(self, t, state):
        self.clock.publish(self.Clock(clock=self.stamp(t)))
        msg = self.Odometry()
        msg.header.stamp = self.stamp(t)
        msg.header.frame_id, msg.child_frame_id = "odom", "base_link"
        p, q, twist = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        p.x, p.y, p.z = map(float, state.pos)
        q.x, q.y, q.z, q.w = map(float, state.quat)
        twist.linear.x, twist.linear.y, twist.linear.z = map(float, state.rot.T @ state.lin_vel)
        twist.angular.x, twist.angular.y, twist.angular.z = map(float, state.rot.T @ state.ang_vel)
        self.odom.publish(msg)

    def publish_camera(self, t, rgb):
        h, w = rgb.shape[:2]
        img = self.Image(height=h, width=w, encoding="rgb8", step=3 * w, data=rgb.tobytes())
        img.header.stamp, img.header.frame_id = self.stamp(t), "camera"
        self.camera.publish(img)
        f = w / 2.0         # 90 degrees field of view
        info = self.CameraInfo(header=img.header, height=h, width=w, distortion_model="plumb_bob", d=[0.0] * 5,
                               k=[f, 0.0, w / 2, 0.0, f, h / 2, 0.0, 0.0, 1.0])
        self.camera_info.publish(info)

    def publish_people(self, t, people):
        msg = self.PoseArray(poses=[self._pose(p) for p in people])
        msg.header.stamp, msg.header.frame_id = self.stamp(t), "odom"
        self.people.publish(msg)

    def publish_goal(self, xy):
        msg = self.PoseStamped(pose=self._pose(xy))
        msg.header.frame_id = "odom"
        self.goal.publish(msg)

    def publish_json(self, publisher, data):
        publisher.publish(self.String(data=json.dumps(data)))


# ------------------------------------------------------------------ main

class Every:
    """True once per period of simulated time."""

    def __init__(self, hz):
        self.period = 1.0 / hz
        self.next = 0.0

    def due(self, t):
        # half a control tick of tolerance, since time only moves in 20 ms steps
        if t < self.next - 0.01:
            return False
        self.next = max(self.next + self.period, t + self.period - 0.01)
        return True


def main():
    global STAGE
    sc = load_scenario(args.scenario, args.seed)
    log(f"scenario {sc['name']}, seed {sc['seed']}")
    stage_utils.create_new_stage()
    STAGE = omni.usd.get_context().get_stage()
    build_scene(sc["scene"])
    ground = Ground(sc["scene"])
    spot = Spot(sc["robot"]["start"], sc["robot"]["start_z"])
    people = add_people(sc, ground)
    head = make_head_camera()
    chase = None
    if args.record:
        chase = Camera("/World/chase_camera", (1920, 1080) if args.hd else (960, 540), focal_mm=18.0, near=0.1)
        chase_rig = ChaseCamera()
        recorder = Recorder(os.path.join(args.run_dir, "frames", "chase"))
    ros = Ros()

    settings = carb.settings.get_settings()
    settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
    settings.set_bool("/app/player/useFixedTimeStepping", True)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(60.0)
    timeline.set_target_framerate(50.0)
    SimulationManager.register_callback(spot.on_physics, IsaacEvents.POST_PHYSICS_STEP)
    app_utils.play(commit=True)
    app.update()
    for p in people:
        p.bind_animation()

    # let the shaders compile and the robot settle on its feet
    sim_time = SimulationManager.get_simulation_time
    while sim_time() < 1.0:
        app.update()
        if spot.error:
            raise spot.error
    for p in people:
        p.draw(first=True)
    from omni.kit.viewport.utility import get_active_viewport
    viewport = get_active_viewport()
    if viewport is not None:
        viewport.updates_enabled = False        # nobody sees it, and it costs 15 % of the frame time

    sidewalk = SidewalkMap(sc["scene"]["sidewalk_grid"])
    metrics = Metrics(sc, sidewalk)
    route = [sc["robot"]["start"][:2], *sc["route"], sc["goal"]]
    carrot = RouteCarrot(route)
    ros.publish_goal(carrot.update(np.array(route[0])))
    ros.publish_json(ros.corridor, sidewalk.corridor(route))
    ros.publish_json(ros.clutter, sc["clutter"])

    head_due, chase_due = Every(CAMERA_HZ), Every(30.0 if args.hd else 10.0)
    goal_due, ground_due = Every(2.0), Every(10.0)
    t_start, wall_start = sim_time(), time.time()
    t_chase = t_start
    ground_z = sc["robot"]["start_z"]
    fallen_since = None
    end = None
    log("episode running")

    while end is None and app.is_running():
        t = sim_time()
        state = spot.state()
        people_xy = [p.walker.step(t - t_start, state.pos[:2]) for p in people]
        spot.cmd[0], spot.cmd[2] = shape_command(*ros.command(t))

        want_head = head_due.due(t)
        want_chase = chase is not None and chase_due.due(t)
        if want_head or want_chase:
            for p in people:
                p.draw()
            if chase:
                chase.look_at(*chase_rig.update(state.pos[:2], state.yaw, ground_z, t - t_chase, first_hit))
                t_chase = t
            timeline.set_current_time(t)    # drives the walking animations
            # Camera images are one frame behind, so render twice. Each update also moves physics by 1/60 s.
            app.update()
            t = sim_time()
            app.update()
            if want_head:
                rgb = head.image()
                if rgb is not None:
                    ros.publish_camera(t, rgb)
                ros.publish_people(t, people_xy)
            if want_chase:
                rgb = chase.image()
                if rgb is not None:
                    recorder.save(rgb, t)
        else:
            # rendering is the slow part, so in between only physics runs
            SimulationManager.step(steps=STEPS_PER_TICK)

        ahead = (sim_time() - t_start) / args.max_rtf - (time.time() - wall_start)
        if ahead > 0:
            time.sleep(ahead)

        t = sim_time()
        state = spot.state()
        xy, z = state.pos[:2], state.pos[2]
        ros.publish_state(t, state)
        if goal_due.due(t):
            ros.publish_goal(carrot.update(xy))
        if ground_due.due(t):
            ground_z = ground(xy, z)

        end = metrics.update(t - t_start, xy, people_xy)
        if spot.error:
            raise spot.error
        if state.rot[2, 2] < 0.5 or z - ground_z < 0.08:     # tipped over, or lying on the ground
            fallen_since = t if fallen_since is None else fallen_since
            if t - fallen_since > 0.5:
                end = "fell"
        else:
            fallen_since = None

    result = metrics.save(os.path.join(args.run_dir, "metrics.json"), end or "closed")
    log(f"done: {json.dumps(result)}")
    log(f"ran at {(sim_time() - t_start) / (time.time() - wall_start):.2f}x real time")
    app.close()


if __name__ == "__main__":
    main()
