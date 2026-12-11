"""overlay_recorder: head-camera video with SocialNav waypoints projected on the ground.

Subscribes /camera/image_raw, /camera/camera_info, /socialnav/waypoints, /odom,
/goal_pose, /socialnav/follower_state; writes JPEG frames to `out_dir`
(stitched into MP4 by scripts/make_videos.sh) and republishes the overlay on
/socialnav/overlay for RViz.

Projection: waypoints (base_link at image time, metres) -> camera via the fixed
mount (`cam_mount` x,y,z in base_link, `cam_pitch_deg`), assuming flat ground
at z = -`base_height` in base_link.
"""

from __future__ import annotations

import json
import math
import os
import threading

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from .frames import world_to_ego, yaw_from_quat


class OverlayRecorder(Node):
    def __init__(self):
        super().__init__("overlay_recorder")
        d = self.declare_parameter
        d("out_dir", "")
        d("cam_mount", [0.28, 0.0, 0.45])
        d("cam_pitch_deg", 5.0)
        d("base_height", 0.16)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.out_dir = g("out_dir")
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            # image stamp (sim time) of every frame, so make_videos.sh can line this video up with the chase one
            self.stamps = open(os.path.join(self.out_dir, "stamps.txt"), "w", buffering=1)
        self.mount = np.asarray(g("cam_mount"), dtype=np.float64)
        self.pitch = math.radians(float(g("cam_pitch_deg")))
        self.base_h = float(g("base_height"))
        self.K = None
        self.wps = None          # base_link at image time (ROS axes)
        self.odom = None
        self.goal = None
        self.mode = ""
        self.n = 0
        self.lock = threading.Lock()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 2)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 2)
        self.create_subscription(Path, "/socialnav/waypoints", self.on_path, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal, latched)
        self.create_subscription(String, "/socialnav/follower_state", self.on_state, 10)
        self.pub = self.create_publisher(Image, "/socialnav/overlay", 2)

    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def on_path(self, msg):
        self.wps = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_from_quat(q.x, q.y, q.z, q.w))

    def on_goal(self, msg):
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y])

    def on_state(self, msg):
        try:
            self.mode = json.loads(msg.data).get("mode", "")
        except ValueError:
            pass

    def project(self, pts_base: np.ndarray) -> np.ndarray:
        """(N,2) ground points in base_link -> (N,2) pixels (NaN if behind camera)."""
        pts = np.column_stack([pts_base, np.full(len(pts_base), -self.base_h)]) - self.mount
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        # camera_link (x fwd, y left, z up) pitched down by `pitch` about y
        x = c * pts[:, 0] - s * pts[:, 2]
        z = s * pts[:, 0] + c * pts[:, 2]
        y = pts[:, 1]
        # optical: z_o = forward, x_o = right(-y), y_o = down(-z)
        zo, xo, yo = x, -y, -z
        uv = np.full((len(pts), 2), np.nan)
        ok = zo > 0.05
        uv[ok, 0] = self.K[0, 0] * xo[ok] / zo[ok] + self.K[0, 2]
        uv[ok, 1] = self.K[1, 1] * yo[ok] / zo[ok] + self.K[1, 2]
        return uv

    def draw_inset(self, bgr, size=170, range_m=2.0):
        """Top-down ego inset (forward = up): robot, SocialNav waypoints (orange), goal direction (green)."""
        h, w = bgr.shape[:2]
        x0, y0 = w - size - 8, h - size - 8
        roi = bgr[y0:y0 + size, x0:x0 + size]
        roi[:] = (roi * 0.35).astype(np.uint8)
        s = (size / 2 - 10) / range_m
        cx, cy = size // 2, int(size * 0.75)

        def px(p):  # ego (x fwd, y left) -> inset pixel
            return int(cx - p[1] * s), int(cy - p[0] * s)

        for r in (0.5, 1.0, 1.5, 2.0):
            cv2.circle(roi, (cx, cy), int(r * s), (90, 90, 90), 1, cv2.LINE_AA)
        if self.goal is not None and self.odom is not None:
            ge = world_to_ego(self.goal[None], np.array(self.odom[:2]), self.odom[2])[0]
            d = ge / (np.linalg.norm(ge) + 1e-9) * range_m * 1.1
            cv2.arrowedLine(roi, (cx, cy), px(d), (60, 220, 60), 2, cv2.LINE_AA, tipLength=0.15)
        if self.wps is not None and len(self.wps):
            pts = [px(p) for p in np.vstack([[0.0, 0.0], self.wps])]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(roi, a, b, (0, 200, 255), 2, cv2.LINE_AA)
            for p in pts[1:]:
                cv2.circle(roi, p, 4, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.rectangle(roi, (cx - 5, cy - 8), (cx + 5, cy + 8), (255, 255, 255), 1)
        cv2.putText(roi, "top-down 2 m", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)

    def on_image(self, msg):
        if self.K is None:
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        bgr = np.ascontiguousarray(img[..., ::-1])
        if self.wps is not None and len(self.wps):
            uv = self.project(np.vstack([[0.0, 0.0], self.wps]))
            pts = [tuple(int(v) for v in p) for p in uv if np.all(np.isfinite(p))]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(bgr, a, b, (0, 220, 255), 3, cv2.LINE_AA)
            for p in pts[1:]:
                cv2.circle(bgr, p, 6, (0, 140, 255), -1, cv2.LINE_AA)
        if self.goal is not None and self.odom is not None:
            ge = world_to_ego(self.goal[None], np.array(self.odom[:2]), self.odom[2])
            uv = self.project(ge)[0]
            dist = float(np.linalg.norm(ge))
            if np.all(np.isfinite(uv)) and 0 <= uv[0] < msg.width:
                cv2.drawMarker(bgr, (int(uv[0]), int(min(uv[1], msg.height - 5))), (60, 220, 60),
                               cv2.MARKER_TRIANGLE_DOWN, 22, 3)
            bearing = math.degrees(math.atan2(ge[0, 1], ge[0, 0]))
            cv2.putText(bgr, f"goal {dist:4.1f} m  bearing {bearing:+5.0f} deg  [{self.mode}]", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        self.draw_inset(bgr)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        cv2.putText(bgr, f"t={t:6.1f}s  SocialNav waypoints", (10, msg.height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if self.out_dir:
            cv2.imwrite(os.path.join(self.out_dir, f"{self.n:06d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.stamps.write(f"{t:.4f}\n")
            self.n += 1
        out = Image()
        out.header = msg.header
        out.height, out.width, out.encoding, out.step = msg.height, msg.width, "bgr8", msg.width * 3
        out.data = bgr.tobytes()
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = OverlayRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
