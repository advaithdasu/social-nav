"""contract_checker: assert the interface contract (topic presence, types and rates).

Listens for `duration_s` (wall clock), then prints a table and exits 0 (PASS) / 1 (FAIL).
Rates are judged in **sim-time Hz** (message count / elapsed /clock time) because the sim
runs slower than real time; wall-clock Hz is shown for reference. Also verifies exactly
one publisher on /clock.

  ros2 run contract_checker check --ros-args -p duration_s:=10.0 -p profile:=sim
"""

from __future__ import annotations

import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message

# topic -> (type, min sim-time Hz, required)
PROFILES = {
    "sim": {
        "/clock": ("rosgraph_msgs/msg/Clock", 10.0, True),
        "/odom": ("nav_msgs/msg/Odometry", 10.0, True),
        "/tf": ("tf2_msgs/msg/TFMessage", 10.0, True),
        "/joint_states": ("sensor_msgs/msg/JointState", 10.0, True),
        "/imu": ("sensor_msgs/msg/Imu", 10.0, True),
        "/camera/image_raw": ("sensor_msgs/msg/Image", 2.0, True),
        "/camera/camera_info": ("sensor_msgs/msg/CameraInfo", 2.0, True),
    },
    "full": {
        "/clock": ("rosgraph_msgs/msg/Clock", 10.0, True),
        "/odom": ("nav_msgs/msg/Odometry", 10.0, True),
        "/tf": ("tf2_msgs/msg/TFMessage", 10.0, True),
        "/joint_states": ("sensor_msgs/msg/JointState", 10.0, True),
        "/imu": ("sensor_msgs/msg/Imu", 10.0, True),
        "/camera/image_raw": ("sensor_msgs/msg/Image", 2.0, True),
        "/camera/camera_info": ("sensor_msgs/msg/CameraInfo", 2.0, True),
        "/cmd_vel": ("geometry_msgs/msg/Twist", 10.0, True),
        "/socialnav/status": ("std_msgs/msg/String", 1.0, True),
        "/socialnav/waypoints": ("nav_msgs/msg/Path", 0.5, False),  # only once a goal is set + history filled
    },
}
LATCHED = {"/goal_pose": "geometry_msgs/msg/PoseStamped"}


class Checker(Node):
    def __init__(self):
        super().__init__("contract_checker")
        self.declare_parameter("duration_s", 10.0)
        self.declare_parameter("profile", "sim")
        self.duration = float(self.get_parameter("duration_s").value)
        self.profile = PROFILES[self.get_parameter("profile").value]
        self.counts = {t: 0 for t in self.profile}
        self.clock_first = None
        self.clock_last = None
        self.first_stamp: dict[str, float] = {}
        self.last_stamp: dict[str, float] = {}
        for topic, (typ, _, _) in self.profile.items():
            cls = get_message(typ)
            qos = qos_profile_sensor_data if "image" in topic or "camera_info" in topic else 10
            self.create_subscription(cls, topic, lambda m, t=topic: self.on_msg(t, m), qos)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.goal_seen = False
        self.create_subscription(get_message(LATCHED["/goal_pose"]), "/goal_pose",
                                 lambda m: setattr(self, "goal_seen", True), latched)

    def on_msg(self, topic, msg):
        self.counts[topic] += 1
        if topic == "/clock":
            t = msg.clock.sec + msg.clock.nanosec * 1e-9
            self.clock_first = t if self.clock_first is None else self.clock_first
            self.clock_last = t
        st = getattr(getattr(msg, "header", None), "stamp", None) or getattr(msg, "clock", None)
        if st is not None:
            t = st.sec + st.nanosec * 1e-9
            self.first_stamp.setdefault(topic, t)
            self.last_stamp[topic] = t


def main(args=None):
    rclpy.init(args=args)
    node = Checker()
    t0 = time.monotonic()
    while time.monotonic() - t0 < node.duration:
        rclpy.spin_once(node, timeout_sec=0.1)
    wall = time.monotonic() - t0
    ok = True
    sim_elapsed = (node.clock_last - node.clock_first) if node.clock_first is not None else 0.0
    print(f"listened {wall:.1f} s wall, {sim_elapsed:.1f} s sim (RTF {sim_elapsed / wall:.2f})")
    print(f"{'topic':28s} {'type':32s} {'msgs':>6s} {'wall Hz':>8s} {'sim Hz':>8s} {'min':>6s}  result")
    for topic, (typ, min_hz, required) in node.profile.items():
        n = node.counts[topic]
        hz = n / wall
        sim_hz = n / sim_elapsed if sim_elapsed > 0 else 0.0
        good = sim_hz >= min_hz
        res = "ok" if good else ("FAIL" if required else "warn")
        ok &= good or not required
        print(f"{topic:28s} {typ:32s} {n:6d} {hz:8.2f} {sim_hz:8.2f} {min_hz:6.1f}  {res}")
    clock_pubs = node.count_publishers("/clock")
    print(f"/clock publishers: {clock_pubs} (expect 1)")
    ok &= clock_pubs == 1
    print(f"/goal_pose latched: {'yes' if node.goal_seen else 'no'}")
    print("CONTRACT", "PASS" if ok else "FAIL")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)
