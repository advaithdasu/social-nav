"""A run's bag -> npz of odom, SocialNav paths (in odom, projected at their image stamp), follower modes, goals
and cmd_vel, for demos/sidewalk_offset.py. Run in the RoboStack env:

  python demos/bag_to_npz.py demos/runs/<run> <out.npz>"""
import json
import math
import sys

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

run, out = sys.argv[1], sys.argv[2]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=run + "/bag", storage_id="mcap"),
       rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
want = ["/clock", "/odom", "/socialnav/waypoints", "/socialnav/follower_state", "/goal_pose", "/cmd_vel"]
r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in want if t in types]))
clock, odom, paths, modes, goals, cmds = [], [], [], [], [], []
st = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9  # noqa: E731
while r.has_next():
    topic, data, tn = r.read_next()
    m = deserialize_message(data, get_message(types[topic]))
    tw = tn * 1e-9
    if topic == "/clock":
        clock.append((tw, m.clock.sec + m.clock.nanosec * 1e-9))
    elif topic == "/odom":
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        odom.append((st(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw))
    elif topic == "/socialnav/waypoints":
        paths.append((st(m.header), [(p.pose.position.x, p.pose.position.y) for p in m.poses]))
    elif topic == "/socialnav/follower_state":
        modes.append((tw, json.loads(m.data).get("mode", "?")))
    elif topic == "/goal_pose":
        goals.append((tw, m.pose.position.x, m.pose.position.y))
    elif topic == "/cmd_vel":
        cmds.append((tw, m.linear.x, m.angular.z))
clock = np.array(clock)
to_sim = lambda t: np.interp(t, clock[:, 0], clock[:, 1])  # noqa: E731
odom = np.array(odom)
odom = odom[np.argsort(odom[:, 0])]
P = []  # t, x, y, yaw, then 5 waypoints in world (x,y)
for t, wps in paths:
    i = min(np.searchsorted(odom[:, 0], t), len(odom) - 1)
    _, x, y, yaw = odom[i]
    c, s = math.cos(yaw), math.sin(yaw)
    w = [(x + c * a - s * b, y + s * a + c * b) for a, b in wps]
    P.append([t, x, y, yaw] + [v for p in w for v in p])
np.savez(out, odom=odom, paths=np.array(P), mode_t=to_sim(np.array([m[0] for m in modes])),
         mode=np.array([m[1] for m in modes]),
         goals=np.array([(to_sim(g[0]), g[1], g[2]) for g in goals]),
         cmds=np.array([(to_sim(c[0]), c[1], c[2]) for c in cmds]))
print("odom", odom.shape, "paths", len(P), "modes", len(modes), "goals", len(goals))
