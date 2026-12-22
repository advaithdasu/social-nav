"""Follows the latest path and publishes /cmd_vel at 20 Hz.

Paths arrive in world coordinates, so the time the model took doesn't shift them. If no new path has come in for a
second, for example because the model server died, the robot stops.
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from .follower import PathFollower
from .geometry import world_to_robot, yaw_from_quat


class FollowerNode(Node):
    def __init__(self):
        super().__init__("path_follower")
        self.follower = PathFollower(max_vx=self.declare_parameter("max_vx", 1.4).value,
                                     max_wz=self.declare_parameter("max_wz", 1.0).value)
        self.pose = None            # t, x, y, yaw
        self.goal = None
        self.path = None
        self.path_wall = self.path_sim = 0.0

        self.create_subscription(Odometry, "/odom", self.on_odom, 50)
        self.create_subscription(Path, "/socialnav/path", self.on_path, 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_timer(0.05, self.tick)

    def on_odom(self, msg):
        p = msg.pose.pose
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.pose = (t, p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_goal(self, msg):
        self.goal = np.array([msg.pose.position.x, msg.pose.position.y])

    def on_path(self, msg):
        if self.pose is None:
            return
        self.path = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
        self.path_wall, self.path_sim = time.monotonic(), self.pose[0]

    def tick(self):
        cmd = Twist()
        if self.pose is not None and self.goal is not None and self.path is not None:
            t, x, y, yaw = self.pose
            # too old only if it is in both wall-clock and simulated time, since the simulation can run very slowly
            stale = time.monotonic() - self.path_wall > 1.0 and t - self.path_sim > 1.0
            if not stale:
                cmd.linear.x, cmd.angular.z = map(float, self.follower.command(
                    world_to_robot(self.path, (x, y), yaw), world_to_robot(self.goal, (x, y), yaw)[0]))
        self.cmd_pub.publish(cmd)


def main():
    rclpy.init()
    try:
        rclpy.spin(FollowerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
