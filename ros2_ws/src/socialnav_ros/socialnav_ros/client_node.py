"""Sends camera frames to the SocialNav server and publishes a path for the follower.

Each request has 5 images, the robot's positions when they were taken, and the goal. SocialNav returns several
sampled paths. Their median heading, pulled part of the way toward the goal, is what the local planner tries to follow.
"""

import base64
import json
import math
import threading
import time
import urllib.request

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .geometry import model_to_robot, robot_to_model, robot_to_world, world_to_robot, wrap, yaw_from_quat
from .planner import Corridor, LocalPlanner, clutter_circles, to_waypoints
from .tracking import Frame, FrameHistory, PeopleTracker

MAX_GOAL_STEPS = 20.0       # SocialNav's training goals are at most about this far away


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class SocialNavClient(Node):
    def __init__(self):
        super().__init__("socialnav_client")
        self.url = self.declare_parameter("server_url", "http://127.0.0.1:18765").value
        self.num_samples = self.declare_parameter("num_samples", 8).value
        self.goal_blend = self.declare_parameter("goal_blend", 0.3).value
        self.use_planner = self.declare_parameter("use_planner", True).value
        self.step_scale = self.declare_parameter("step_scale", 0.5).value
        self.history = FrameHistory(dt=self.declare_parameter("history_dt", 1.0).value)
        log_file = self.declare_parameter("log_file", "").value
        self.log = open(log_file, "w", buffering=1) if log_file else None

        self.people = PeopleTracker()
        self.pose = None            # t, x, y, yaw
        self.goal = None
        self.corridor = self.clutter = self.planner = None
        self.last_sent = None       # time of the last image sent
        self.busy = False
        self.lock = threading.Lock()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 2)
        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal, latched)
        self.create_subscription(PoseArray, "/sim/pedestrians", self.on_people, 10)
        self.create_subscription(String, "/sim/corridor", self.on_corridor, latched)
        self.create_subscription(String, "/sim/clutter", self.on_clutter, latched)
        self.path_pub = self.create_publisher(Path, "/socialnav/path", 10)
        self.overlay_pub = self.create_publisher(String, "/socialnav/overlay", 10)
        # wall-clock timer, because the model takes the same wall-clock time however slow the simulation is
        self.create_timer(0.05, self.send_request, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_odom(self, msg):
        p = msg.pose.pose
        self.pose = (seconds(msg.header.stamp), p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_goal(self, msg):
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y])

    def on_people(self, msg):
        with self.lock:
            self.people.update(seconds(msg.header.stamp), [[p.position.x, p.position.y] for p in msg.poses])

    def on_corridor(self, msg):
        self.corridor = Corridor(**json.loads(msg.data))

    def on_clutter(self, msg):
        self.clutter = clutter_circles(json.loads(msg.data)["items"])

    def on_image(self, msg):
        t = seconds(msg.header.stamp)
        if self.pose is None or not self.history.wants(t):
            return
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        ok, jpeg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            self.history.add(Frame(t, jpeg.tobytes(), *self.pose[1:]))

    def send_request(self):
        frames = self.history.select()
        if self.busy or not frames or self.goal is None or self.corridor is None or self.clutter is None:
            return
        frame = frames[-1]
        if frame.t == self.last_sent:
            return
        self.last_sent = frame.t

        here = (frame.x, frame.y)
        history = robot_to_model(world_to_robot([[f.x, f.y] for f in frames], here, frame.yaw), self.step_scale)
        goal = robot_to_model(world_to_robot(self.goal, here, frame.yaw)[0], self.step_scale)
        goal *= min(1.0, MAX_GOAL_STEPS / max(np.linalg.norm(goal), 1e-9))
        request = {"images": [base64.b64encode(f.image).decode() for f in frames], "history": history.tolist(),
                   "goal": goal.tolist(), "num_samples": self.num_samples}
        self.busy = True
        threading.Thread(target=self.predict, args=(request, frame), daemon=True).start()

    def predict(self, request, frame):
        """Runs in its own thread so the node keeps receiving messages while the model works."""
        start = time.monotonic()
        try:
            req = urllib.request.Request(self.url + "/predict", data=json.dumps(request).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                samples = model_to_robot(json.loads(resp.read())["samples"], self.step_scale)
            latency = time.monotonic() - start
            samples = np.array([robot_to_world(s, (frame.x, frame.y), frame.yaw) for s in samples])
            info = {"t": frame.t, "latency_s": round(latency, 3), "pose": self.pose[1:],
                    "samples": samples.round(3).tolist()}
            info.update(self.publish_path(samples, frame))
            self.overlay_pub.publish(String(data=json.dumps(info)))
            if self.log:
                self.log.write(json.dumps(info) + "\n")
        except (OSError, KeyError, ValueError) as e:
            self.get_logger().warn(f"request failed: {e!r}", throttle_duration_sec=2)
        finally:
            self.busy = False

    def publish_path(self, samples, frame):
        """samples: (N, 5, 2) world positions. Picks or plans a path, publishes it and returns what to log."""
        ends = samples[:, -1] - (frame.x, frame.y)
        headings = np.arctan2(ends[:, 1], ends[:, 0])
        median = headings[0] + np.median(wrap(headings - headings[0]))      # relative to the first, so it can't wrap
        middle = int(np.abs(wrap(headings - median)).argmin())
        if self.use_planner:
            # plan from where the robot is by now, not from where the image was taken
            t, x, y, yaw = self.pose
            with self.lock:
                people, velocities = self.people.at(t)
            want = headings[middle]
            want += self.goal_blend * wrap(math.atan2(self.goal[1] - y, self.goal[0] - x) - want)
            if self.planner is None:
                self.planner = LocalPlanner(self.corridor, self.clutter)
            plan = self.planner.plan((x, y), yaw, want, people, velocities)
            path = to_waypoints(plan, (x, y))
            info = {"plan": plan.path[::3].round(3).tolist(), "speed": plan.speed, "turn": round(plan.turn, 3)}
        else:
            path = samples[middle]
            info = {"plan": path.round(3).tolist()}

        msg = Path()
        msg.header.frame_id = "odom"
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(frame.t), int((frame.t % 1.0) * 1e9)
        for x, y in path:
            pose = PoseStamped(header=msg.header)
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        self.path_pub.publish(msg)
        return info


def main():
    rclpy.init()
    try:
        rclpy.spin(SocialNavClient())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
