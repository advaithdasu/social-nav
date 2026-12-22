"""Draws SocialNav's samples (grey) and the planned path (orange) onto the head camera image, for videos.

Saves the frames as JPEGs, with a small top-down view in the corner where people are red and the goal is green.
"""

import json
import math
import os

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .geometry import world_to_robot, yaw_from_quat

# where the camera sits on Spot, same as in sim/spot_sim.py
MOUNT = np.array([0.5, 0.0, 0.2])
PITCH = math.radians(5)
BODY_HEIGHT = 0.54          # m above the ground while walking

GREY, ORANGE = (190, 190, 190), (0, 150, 255)       # BGR
RED, GREEN, WHITE = (70, 70, 235), (60, 220, 60), (255, 255, 255)


class Overlay(Node):
    def __init__(self):
        super().__init__("overlay")
        self.out_dir = self.declare_parameter("out_dir", "overlay").value
        os.makedirs(self.out_dir, exist_ok=True)
        self.stamps = open(os.path.join(self.out_dir, "stamps.txt"), "w", buffering=1)
        self.n = 0
        self.pose = self.goal = None
        self.people = np.zeros((0, 2))
        self.prediction = {"samples": [], "plan": []}

        self.create_subscription(Image, "/camera/image_raw", self.on_image, 2)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(String, "/socialnav/overlay", self.on_prediction, 10)
        self.create_subscription(PoseArray, "/sim/pedestrians", self.on_people, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def on_odom(self, msg):
        p = msg.pose.pose
        self.pose = (np.array([p.position.x, p.position.y]), yaw_from_quat(p.orientation))

    def on_prediction(self, msg):
        self.prediction = json.loads(msg.data)

    def on_people(self, msg):
        self.people = np.array([[p.position.x, p.position.y] for p in msg.poses]).reshape(-1, 2)

    def on_goal(self, msg):
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y])

    def on_image(self, msg):
        if self.pose is None:
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)[..., ::-1].copy()

        def camera(p):
            """Pixel of a point on the ground (robot frame), or None if it is behind the camera."""
            x, y, z = np.array([p[0], p[1], -BODY_HEIGHT]) - MOUNT
            forward = math.cos(PITCH) * x - math.sin(PITCH) * z
            up = math.sin(PITCH) * x + math.cos(PITCH) * z
            if forward < 0.05:
                return None
            f = msg.width / 2       # 90 degrees field of view
            return int(msg.width / 2 - f * y / forward), int(msg.height / 2 - f * up / forward)

        self.draw(img, camera)

        # top-down view, robot at the bottom facing up, 4 m to the top
        size, scale = 170, 18.0
        corner = img[-size - 8:-8, -size - 8:-8]
        corner[:] = (0.35 * corner).astype(np.uint8)
        inset = corner.copy()

        def top_down(p):
            return int(size / 2 - scale * p[1]), int(0.75 * size - scale * p[0])

        for r in range(1, 5):
            cv2.circle(inset, top_down((0, 0)), int(r * scale), (90, 90, 90), 1, cv2.LINE_AA)
        for p in world_to_robot(self.people, *self.pose):
            if np.linalg.norm(p) < 6.0:
                cv2.circle(inset, top_down(p), 5, RED, -1, cv2.LINE_AA)
        self.draw(inset, top_down)
        x, y = top_down((0, 0))
        cv2.rectangle(inset, (x - 5, y - 8), (x + 5, y + 8), WHITE, 1)
        corner[:] = inset

        cv2.imwrite(os.path.join(self.out_dir, f"{self.n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.stamps.write(f"{msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9:.4f}\n")
        self.n += 1

    def draw(self, img, to_pixel):
        def line(world, color, width):
            pts = world_to_robot(world, *self.pose)
            pts = np.vstack([[0.0, 0.0], pts[pts[:, 0] > 0]])       # leave out what the robot has passed already
            pts = [p for p in map(to_pixel, pts) if p is not None]
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, color, width, cv2.LINE_AA)

        for sample in self.prediction["samples"]:
            line(sample, GREY, 1)
        if self.prediction["plan"]:
            line(self.prediction["plan"], ORANGE, 3)
        if self.goal is not None:
            p = to_pixel(world_to_robot(self.goal, *self.pose)[0])
            if p is not None:
                cv2.drawMarker(img, p, GREEN, cv2.MARKER_TRIANGLE_DOWN, 14, 2)


def main():
    rclpy.init()
    try:
        rclpy.spin(Overlay())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
