# Architecture

```
┌──────────── Isaac Sim 6.2 (headless, GPU A, $ISAACSIM_VENV python) ─────────────────────┐
│ sim/go2_sim.py                                                                          │
│   scene: Gaussian-splat USDZ + invisible ground/collider (or a bare test floor),       │
│          optional props and scripted pedestrians (docs/SPLATS.md)                      │
│   Go2 + SidewalkBench / Isaac Lab policy (own obs loop; 200 Hz CPU PhysX / 50 Hz ctrl) │
│   GaitShaper: desired /cmd_vel  ->  policy command (deadband, gait start, arcs, unstick)│
│   loop: unrendered 50 Hz physics ticks; Kit renders only at the 10 Hz camera rate      │
│   head camera 640x480 @10 Hz (CameraSensor rgb), chase camera for recording            │
│   metrics: success, collisions, min ped distance, falls, walkable-region use           │
│   rclpy (bundled Jazzy):  /clock /odom /tf /tf_static /joint_states /imu               │
│                            /camera/image_raw /camera/camera_info /goal_pose(latched)   │
│                            /sim/pedestrians /sim/episode      sub: /cmd_vel           │
└───────────────────────────────┬─────────────────────────────────────────────────────────┘
                                │ ROS 2 Jazzy, domain 74, localhost-only (FastDDS)
┌───────────────────────────────┴─────────────────────────────────────────────────────────┐
│ RoboStack Jazzy env ($WORK/envs/ros2_jazzy), ros2_ws (colcon)  — use_sim_time everywhere │
│   socialnav_client  (socialnav_ros): 1 s-spaced 5-frame history, ego/model frames,      │
│                      POST /predict, -> /socialnav/waypoints (Path, base_link@image t)   │
│   waypoint_follower (waypoint_follower): re-project with odom, pure pursuit, align mode,│
│                      watchdog, /socialnav/enable e-stop (off at start) -> /cmd_vel      │
│   overlay_recorder  (socialnav_ros): waypoints projected into the head camera -> frames │
│   contract_checker, rosbag2 (mcap), rviz2 (go2_sim_bringup)                             │
└───────────────────────────────┬─────────────────────────────────────────────────────────┘
                                │ HTTP JSON on 127.0.0.1:18765 (JPEG base64 + float arrays)
┌───────────────────────────────┴─────────────────────────────────────────────────────────┐
│ SocialNav server (vlm_server/server.py, Python 3.11 venv, GPU B, memory fraction 0.6)    │
│   SocialNav's own SocialNavModel (Qwen2.5-VL-3B SAFE-GRPO + flow-matching action expert)│
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

Why three processes: SocialNav needs Python 3.11 + a patched `transformers`; Isaac Sim 6.2 and Jazzy are
Python 3.12. The HTTP boundary keeps the model off the sim GPU and out of the ROS tree.

## Entry points

`preflight.sh` → `run_vlm.sh` → `run_sim.sh` → `run_stack.sh` → `shutdown.sh`, all wrapped by
`run_demo.sh <scenario>`. Each long-running piece is a tmux session `sngo2-<name>` logging to `$WORK/logs/<name>.log`.

## Topic contract

| Topic | Type | Owner | Rate (sim time) |
|---|---|---|---|
| `/clock` | rosgraph_msgs/Clock | sim (only publisher) | 50 Hz |
| `/odom`, `/tf` | nav_msgs/Odometry, tf2_msgs/TFMessage | sim | 50 Hz |
| `/tf_static` | base_link→camera_link→camera_optical_frame | sim | latched |
| `/joint_states`, `/imu` | sensor_msgs | sim | 50 Hz |
| `/camera/image_raw`, `/camera/camera_info` | sensor_msgs | sim | 10 Hz |
| `/chase/image_raw` | sensor_msgs/Image (third-person, only with `--chase-live`) | sim | 10 Hz |
| `/goal_pose` | geometry_msgs/PoseStamped (odom) | sim (scenario) or `goal_publisher` | latched |
| `/sim/pedestrians` | geometry_msgs/PoseArray | sim | 10 Hz |
| `/sim/episode` | std_msgs/String (JSON) | sim | 2 Hz + final |
| `/socialnav/waypoints` | nav_msgs/Path (5 poses, base_link at image stamp) | client | per inference (~2 Hz wall) |
| `/socialnav/status` | std_msgs/String (JSON: latency, age, goal dist, errors) | client | 2 Hz wall |
| `/cmd_vel` | geometry_msgs/Twist | follower | 20 Hz |
| `/socialnav/follower_state` | std_msgs/String (JSON: mode) | follower | 20 Hz |
| `/socialnav/enable` | std_srvs/SetBool (service) | follower | — |
| `/socialnav/overlay` | sensor_msgs/Image | overlay_recorder | 10 Hz |

`contract_checker` (`ros2 run contract_checker check --ros-args -p profile:=full`) asserts these rates and that
`/clock` has exactly one publisher.
