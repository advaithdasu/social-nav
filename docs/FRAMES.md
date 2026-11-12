# Frames

Tested by `ros2_ws/src/socialnav_ros/test/test_frames_history.py` and
`ros2_ws/src/waypoint_follower/test/test_core.py`.

| Frame | Axes | Units | Used by |
|---|---|---|---|
| `odom` | = Isaac world frame (z up). Ground-truth odometry; Isaac publishes `odom → base_link` only, **no `map → odom`** | m | sim, client, follower, RViz |
| `base_link` | REP-103: x forward, y left, z up (Go2 `base` link) | m | waypoints (`/socialnav/waypoints`, stamped with the *image* time), `/cmd_vel` |
| `camera_link` | base_link + mount `[0.28, 0, 0.45]` (≈0.6 m above ground while walking), pitch 5° down | m | static TF |
| `camera_optical_frame` | z forward, x right, y down (REP-103 optical) | m | `/camera/image_raw`, `/camera/camera_info` |
| SocialNav model frame | **+X right, +Y forward**, origin = robot at the newest history frame | step units (m / `step_scale`) | `/predict` request/response |

## ROS ego ↔ SocialNav

```
model_X = -ros_y / s        ros_x =  model_Y * s
model_Y =  ros_x / s        ros_y = -model_X * s          s = step_scale (0.5 m)
```

Checks (unit tests):
* goal straight ahead (ROS `(d, 0)`) → model `(0, d/s)`;
* goal 90° right (ROS `(0, -d)`) → model `(+d/s, 0)`;
* model waypoints curving to +X (right) → ROS waypoints with y < 0 → follower yaw rate < 0 (turn right).

## Latency compensation

The client stamps each `Path` with the newest history image's stamp. The follower keeps 8 s of odometry,
converts the waypoints to `odom` with the pose at that stamp, then into the *current* `base_link` every
control tick (20 Hz).

## Isaac specifics

* USD camera looks down −Z with +Y up; the head camera's local orient quaternion is
  `pitch_q * (w=0.5, x=0.5, y=−0.5, z=−0.5)` (camera −Z → robot +X, camera +Y → robot +Z).
* Articulation quaternions are `wxyz`; ROS messages `xyzw`.
* Pedestrian character assets face +Y locally; their root is rotated by `heading − 90°`.
