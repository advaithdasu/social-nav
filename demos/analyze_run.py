"""Offline analysis of a run's rosbag (run with the RoboStack env's python).

  python demos/analyze_run.py demos/runs/<run>        -> prints + writes <run>/analysis.json

Reports: follower mode time shares (sim time), SocialNav waypoint statistics (reach,
end heading relative to the robot and relative to the goal bearing), command stats,
inference latency, and how often SocialNav's own heading pointed toward the goal.
"""

import json
import math
import os
import sys
from collections import Counter

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read(bag_dir, topics):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id="mcap"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    out = {t: [] for t in topics}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        out[topic].append((t_ns * 1e-9, deserialize_message(data, get_message(types[topic]))))
    return out


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    run = sys.argv[1]
    d = read(os.path.join(run, "bag"), ["/clock", "/odom", "/socialnav/waypoints", "/socialnav/follower_state",
                                         "/socialnav/status", "/cmd_vel", "/goal_pose"])
    # map bag (wall) time -> sim time via /clock
    ck = np.array([[t, m.clock.sec + m.clock.nanosec * 1e-9] for t, m in d["/clock"]])
    to_sim = (lambda t: float(np.interp(t, ck[:, 0], ck[:, 1]))) if len(ck) else (lambda t: t)
    goal = None
    if d["/goal_pose"]:
        g = d["/goal_pose"][-1][1].pose.position
        goal = np.array([g.x, g.y])
    odom = [(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y,
             yaw(m.pose.pose.orientation)) for _, m in d["/odom"]]
    odom_t = np.array([o[0] for o in odom])

    # mode shares (sim time)
    modes = [(to_sim(t), json.loads(m.data)["mode"]) for t, m in d["/socialnav/follower_state"]]
    share = Counter()
    for (t0, m0), (t1, _) in zip(modes[:-1], modes[1:]):
        share[m0] += t1 - t0
    total = sum(share.values()) or 1.0

    # waypoint stats
    reach, rel_head, toward_goal, goal_err = [], [], 0, []
    for _, m in d["/socialnav/waypoints"]:
        pts = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses])
        if not len(pts):
            continue
        end = pts[-1]
        reach.append(float(np.linalg.norm(end)))
        h = math.atan2(end[1], end[0])
        rel_head.append(math.degrees(h))
        if goal is not None and len(odom):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            i = int(np.clip(np.searchsorted(odom_t, t), 0, len(odom) - 1))
            _, x, y, th = odom[i]
            gb = math.atan2(goal[1] - y, goal[0] - x) - th
            gb = math.atan2(math.sin(gb), math.cos(gb))
            err = math.degrees(math.atan2(math.sin(h - gb), math.cos(h - gb)))
            goal_err.append(err)
            toward_goal += abs(err) < 20
    cmd = np.array([[m.linear.x, m.angular.z] for _, m in d["/cmd_vel"]]) if d["/cmd_vel"] else np.zeros((0, 2))
    lats = [v for _, m in d["/socialnav/status"] for v in json.loads(m.data).get("latencies_ms", [])]
    res = {
        "mode_share": {k: round(v / total, 3) for k, v in share.most_common()},
        "n_waypoint_msgs": len(reach),
        "waypoint_reach_m": {"mean": float(np.mean(reach)) if reach else None, "max": float(np.max(reach)) if reach else None},
        "waypoint_end_heading_deg": {"mean": float(np.mean(rel_head)) if rel_head else None,
                                     "std": float(np.std(rel_head)) if rel_head else None},
        "waypoint_vs_goal_bearing_deg": {"mean_abs": float(np.mean(np.abs(goal_err))) if goal_err else None,
                                         "share_within_20deg": toward_goal / len(goal_err) if goal_err else None},
        "cmd_vel": {"mean_vx": float(cmd[:, 0].mean()) if len(cmd) else None,
                    "mean_abs_wz": float(np.abs(cmd[:, 1]).mean()) if len(cmd) else None},
        "latency_ms": {"mean": float(np.mean(lats)) if lats else None, "p50": float(np.median(lats)) if lats else None,
                       "p90": float(np.percentile(lats, 90)) if lats else None, "n": len(lats)},
    }
    print(json.dumps(res, indent=2))
    with open(os.path.join(run, "analysis.json"), "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
