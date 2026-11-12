"""waypoint_follower: /socialnav/waypoints (+ /odom, /goal_pose) -> /cmd_vel.

* Waypoints arrive in base_link at the *image* stamp; they're re-projected into
  odom with the buffered odom pose at that stamp, then into the current
  base_link every control tick (so latency doesn't skew steering).
* Watchdog: zero /cmd_vel if the newest waypoints are older than
  `stale_timeout_s` (wall clock) -> e.g. VLM server killed.
* `/socialnav/enable` (std_srvs/SetBool) software e-stop; **disabled at start**.
* Stops inside `goal_tolerance`; command envelope clamped.
"""

from __future__ import annotations

import bisect
import json
import math
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .core import Command, FollowerParams, WaypointFollowerCore, clamp_command


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _to_ego(pts, x, y, yaw):
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2) - np.array([x, y])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1]], axis=1)


def _to_world(pts, x, y, yaw):
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * p[:, 0] - s * p[:, 1] + x, s * p[:, 0] + c * p[:, 1] + y], axis=1)


class WaypointFollower(Node):
    def __init__(self):
        super().__init__("waypoint_follower")
        d = self.declare_parameter
        d("waypoints_topic", "/socialnav/waypoints")
        d("odom_topic", "/odom")
        d("goal_topic", "/goal_pose")
        d("cmd_topic", "/cmd_vel")
        d("rate_hz", 20.0)
        d("stale_timeout_s", 1.0)
        d("start_enabled", False)
        fp = FollowerParams()
        for k, v in fp.__dict__.items():
            d(k, v)
        d("max_vy", 0.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.params = FollowerParams(**{k: type(v)(g(k)) for k, v in fp.__dict__.items()})
        self.core = WaypointFollowerCore(self.params)
        self.stale_timeout = float(g("stale_timeout_s"))
        self.max_vy = float(g("max_vy"))
        self.enabled = bool(g("start_enabled"))

        self.odom_buf: deque = deque(maxlen=400)  # (t, x, y, yaw) ~8 s at 50 Hz
        self.wps_world: np.ndarray | None = None
        self.wps_wall: float | None = None
        self.goal_xy: np.ndarray | None = None
        self.last_mode = "init"

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Path, g("waypoints_topic"), self.on_path, 10)
        self.create_subscription(Odometry, g("odom_topic"), self.on_odom, 50)
        self.create_subscription(PoseStamped, g("goal_topic"), self.on_goal, latched)
        self.pub_cmd = self.create_publisher(Twist, g("cmd_topic"), 10)
        self.pub_state = self.create_publisher(String, "/socialnav/follower_state", 10)
        self.create_service(SetBool, "/socialnav/enable", self.on_enable)
        self.create_timer(1.0 / float(g("rate_hz")), self.tick)
        self.get_logger().info(f"follower ready (enabled={self.enabled}, align_mode={self.params.align_mode}, "
                               f"max_vx={self.params.max_vx}, max_wz={self.params.max_wz})")

    def on_enable(self, req, resp):
        self.enabled = bool(req.data)
        self.core.reset()
        resp.success = True
        resp.message = f"socialnav {'enabled' if self.enabled else 'disabled'}"
        self.get_logger().info(resp.message)
        if not self.enabled:
            self.pub_cmd.publish(Twist())
        return resp

    def on_odom(self, msg: Odometry) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.odom_buf and t < self.odom_buf[-1][0]:
            self.odom_buf.clear()  # sim reset
        p = msg.pose.pose
        self.odom_buf.append((t, p.position.x, p.position.y, _yaw(p.orientation)))

    def pose_at(self, t: float):
        if not self.odom_buf:
            return None
        ts = [o[0] for o in self.odom_buf]
        i = min(max(bisect.bisect_left(ts, t), 0), len(ts) - 1)
        if i > 0 and abs(ts[i - 1] - t) < abs(ts[i] - t):
            i -= 1
        return self.odom_buf[i]

    def on_goal(self, msg: PoseStamped) -> None:
        g = np.array([msg.pose.position.x, msg.pose.position.y])
        # a route carrot moves a little every update; only a real new goal restarts the align stage
        if self.goal_xy is None or float(np.linalg.norm(g - self.goal_xy)) > 2.0:
            self.core.reset()
        self.goal_xy = g

    def on_path(self, msg: Path) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pose = self.pose_at(t)
        if pose is None or not msg.poses:
            return
        pts = np.array([[ps.pose.position.x, ps.pose.position.y] for ps in msg.poses])
        self.wps_world = _to_world(pts, pose[1], pose[2], pose[3])
        self.wps_wall = time.monotonic()

    def tick(self) -> None:
        cmd = Command(mode="disabled")
        if self.enabled and self.odom_buf:
            _, x, y, yaw = self.odom_buf[-1]
            goal_ego = None if self.goal_xy is None else _to_ego(self.goal_xy[None], x, y, yaw)[0]
            stale = self.wps_wall is None or time.monotonic() - self.wps_wall > self.stale_timeout
            wps_ego = None if (stale or self.wps_world is None) else _to_ego(self.wps_world, x, y, yaw)
            if goal_ego is None:
                cmd = Command(mode="no_goal")
            else:
                cmd = self.core.compute(wps_ego, goal_ego)
                if stale and cmd.mode != "align" and cmd.mode != "arrived":
                    cmd = Command(mode="watchdog_stale")
        cmd = clamp_command(cmd, self.params.max_vx, self.max_vy, self.params.max_wz)
        tw = Twist()
        tw.linear.x, tw.linear.y, tw.angular.z = float(cmd.vx), float(cmd.vy), float(cmd.wz)
        self.pub_cmd.publish(tw)
        if cmd.mode != self.last_mode:
            self.get_logger().info(f"mode: {self.last_mode} -> {cmd.mode}")
            self.last_mode = cmd.mode
        self.pub_state.publish(String(data=json.dumps({"mode": cmd.mode, "vx": cmd.vx, "wz": cmd.wz,
                                                       "enabled": self.enabled})))


def main(args=None):
    rclpy.init(args=args)
    node = WaypointFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub_cmd.publish(Twist())
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
