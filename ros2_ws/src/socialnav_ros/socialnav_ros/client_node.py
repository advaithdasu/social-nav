"""socialnav_client: camera + odom + goal -> SocialNav server -> /socialnav/waypoints.

* Keeps a time-spaced history (History, spacing `history_dt` sim seconds) of
  (JPEG frame, odom pose). Frames are stored at most every `store_dt`.
* At `rate_hz` (wall clock) and when a goal is known, builds the request:
  5 images (oldest first), 5 history positions + goal in the robot's ego frame
  at the newest frame, converted to SocialNav's frame (+X right, +Y forward)
  and step units (metres / step_scale), goal clipped to `max_goal_steps`.
* The HTTP call runs in a worker thread so callbacks never block; at most one
  request is in flight (stale results are still published, stamped with the
  image time so the follower can re-project them).
* Publishes nav_msgs/Path in `base_link` at the image stamp (ROS axes, metres) and
  a JSON status string (latency, inference age, goal distance, errors).
"""

from __future__ import annotations

import base64
import json
import math
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .frames import clip_norm, ego_to_world, model_to_ros, ros_to_model, world_to_ego, yaw_from_quat
from .history import Frame, History


def encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    import cv2  # opencv ships in the RoboStack env (PIL does not)

    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


class SocialNavClient(Node):
    def __init__(self):
        super().__init__("socialnav_client")
        p = self.declare_parameter
        p("server_url", "http://127.0.0.1:18765")
        p("image_topic", "/camera/image_raw")
        p("odom_topic", "/odom")
        p("goal_topic", "/goal_pose")
        p("waypoints_topic", "/socialnav/waypoints")
        p("status_topic", "/socialnav/status")
        p("rate_hz", 4.0)                 # request rate cap (wall clock); server latency bounds it anyway
        p("history_dt", 1.0)              # sim seconds between history frames
        p("store_dt", 0.2)
        p("step_scale", 0.5)              # metres per SocialNav step unit
        p("max_goal_steps", 20.0)
        p("request_timeout_s", 5.0)
        p("jpeg_quality", 90)
        p("seed", -1)                     # >= 0 -> deterministic flow noise
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.url = g("server_url").rstrip("/")
        self.step_scale = float(g("step_scale"))
        self.max_goal_steps = float(g("max_goal_steps"))
        self.timeout = float(g("request_timeout_s"))
        self.jpeg_q = int(g("jpeg_quality"))
        self.seed = int(g("seed"))
        self.hist = History(n=5, dt=float(g("history_dt")), min_store_dt=float(g("store_dt")))

        self.odom: tuple[float, float, float, float] | None = None  # t, x, y, yaw
        self.goal_xy: np.ndarray | None = None
        self.lock = threading.Lock()
        self.inflight = False
        self.last_result_wall = None
        self.last_latency_ms = None
        self.n_ok = 0
        self.n_err = 0
        self.last_error = ""
        self._pending_latencies: list[float] = []

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Image, g("image_topic"), self.on_image, 2)
        self.create_subscription(Odometry, g("odom_topic"), self.on_odom, 20)
        self.create_subscription(PoseStamped, g("goal_topic"), self.on_goal, latched)
        self.pub_path = self.create_publisher(Path, g("waypoints_topic"), 10)
        self.pub_status = self.create_publisher(String, g("status_topic"), 10)
        # Request/status timers run on the steady wall clock, not sim time: inference latency is
        # wall-clock, and at sim RTF ~0.3 a sim-time timer would throttle requests to ~1 Hz wall.
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0 / float(g("rate_hz")), self.tick, clock=steady)
        self.create_timer(0.5, self.publish_status, clock=steady)
        self.get_logger().info(f"server={self.url} history_dt={self.hist.dt}s step_scale={self.step_scale}m")

    # ------------------------------------------------------------------ callbacks
    def on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.odom = (t, msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_from_quat(q.x, q.y, q.z, q.w))

    def on_goal(self, msg: PoseStamped) -> None:
        self.goal_xy = np.array([msg.pose.position.x, msg.pose.position.y])
        self.get_logger().info(f"goal set: {self.goal_xy.tolist()} ({msg.header.frame_id})")

    def on_image(self, msg: Image) -> None:
        if self.odom is None:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.hist.latest() is not None and t - self.hist.latest().stamp < self.hist.min_store_dt:
            return
        if msg.encoding not in ("rgb8", "bgr8"):
            self.get_logger().warn(f"unsupported encoding {msg.encoding}", throttle_duration_sec=5)
            return
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step // 3, 3)[:, : msg.width]
        if msg.encoding == "bgr8":
            rgb = rgb[..., ::-1]
        _, x, y, yaw = self.odom  # nearest odom (published every sim frame, so <= 20 ms off)
        with self.lock:
            self.hist.add(Frame(stamp=t, image=encode_jpeg(np.ascontiguousarray(rgb), self.jpeg_q), x=x, y=y, yaw=yaw))

    # ------------------------------------------------------------------ inference
    def build_request(self):
        with self.lock:
            frames = self.hist.select()
        if len(frames) < 5 or self.goal_xy is None:
            return None
        cur = frames[-1]
        pose = np.array([cur.x, cur.y])
        hist_ego = world_to_ego(np.array([[f.x, f.y] for f in frames]), pose, cur.yaw)
        goal_ego = world_to_ego(self.goal_xy[None], pose, cur.yaw)[0]
        hist_m = ros_to_model(hist_ego, self.step_scale)
        goal_m = clip_norm(ros_to_model(goal_ego[None], self.step_scale)[0], self.max_goal_steps)
        body = {"images": [base64.b64encode(f.image).decode() for f in frames],
                "history": hist_m.tolist(), "goal": goal_m.tolist()}
        if self.seed >= 0:
            body["seed"] = self.seed
        return body, cur, float(np.linalg.norm(goal_ego))

    def tick(self) -> None:
        if self.inflight:
            return
        req = self.build_request()
        if req is None:
            return
        self.inflight = True
        threading.Thread(target=self._call, args=req, daemon=True).start()

    def _call(self, body, frame: Frame, goal_dist: float) -> None:
        t0 = time.monotonic()
        try:
            data = json.dumps(body).encode()
            r = urllib.request.Request(self.url + "/predict", data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=self.timeout) as resp:
                out = json.loads(resp.read())
            if "error" in out:
                raise RuntimeError(out["error"])
            wp_model = np.asarray(out["waypoints"], dtype=np.float64)
            wp_ros = model_to_ros(wp_model, self.step_scale)
            self.publish_path(wp_ros, frame)
            self.last_latency_ms = (time.monotonic() - t0) * 1000.0
            self.last_result_wall = time.monotonic()
            self.n_ok += 1
            with self.lock:
                self._pending_latencies.append(self.last_latency_ms)
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            self.n_err += 1
            self.last_error = repr(exc)[:200]
            self.get_logger().warn(f"inference failed: {self.last_error}", throttle_duration_sec=2)
        finally:
            self.inflight = False

    def publish_path(self, wp_ros: np.ndarray, frame: Frame) -> None:
        path = Path()
        sec = int(frame.stamp)
        path.header.stamp.sec = sec
        path.header.stamp.nanosec = int((frame.stamp - sec) * 1e9)
        # Waypoints are relative to base_link *at the image stamp*; consumers re-project them
        # with odom/TF at that stamp (the follower keeps its own odom buffer for this).
        path.header.frame_id = "base_link"
        for x, y in wp_ros:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.pub_path.publish(path)

    def publish_status(self) -> None:
        age = None if self.last_result_wall is None else time.monotonic() - self.last_result_wall
        goal_dist = None
        if self.odom is not None and self.goal_xy is not None:
            goal_dist = float(math.hypot(self.goal_xy[0] - self.odom[1], self.goal_xy[1] - self.odom[2]))
        with self.lock:
            lats, self._pending_latencies = self._pending_latencies, []
        d = {"latency_ms": self.last_latency_ms, "inference_age_s": age, "goal_dist_m": goal_dist,
             "ok": self.n_ok, "errors": self.n_err, "last_error": self.last_error,
             "history_frames": len(self.hist), "latencies_ms": lats}
        self.pub_status.publish(String(data=json.dumps(d)))


def main(args=None):
    rclpy.init(args=args)
    node = SocialNavClient()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


# Re-exported for tests
__all__ = ["SocialNavClient", "ego_to_world"]
