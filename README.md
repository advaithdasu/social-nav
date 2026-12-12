# SocialNav × Unitree Go2 in Isaac Sim

[SocialNav](https://github.com/AMAP-EAI/SocialNav) driving a simulated Unitree Go2 through Gaussian-splat scans of real sidewalks, in Isaac Sim 6.2 with ROS 2 Jazzy.

SocialNav is a navigation model (Qwen2.5-VL-3B with a flow-matching action expert) that looks at camera frames and predicts where to walk next. Its authors ran it on a real robot dog. I put it in a simulator so I can script scenes, rerun them with different seeds and record everything.

The model runs as an HTTP server on one GPU and gets frames from the Go2's head camera. A ROS 2 stack turns its waypoints into `/cmd_vel`, and the Go2 walks with [SidewalkBench](https://huggingface.co/datasets/UCLA-VAIL/SidewalkBench-Assets)'s locomotion policy in Isaac Sim on the other GPU. The scenes are 3D Gaussian splats of real places, either SidewalkBench's scanned sidewalks or your own capture, so the camera sees something close to the real footage the model was trained on. Each run saves videos, a rosbag and metrics.

## What I found

- The stack works end to end, but SocialNav barely responds to the goal. Moving the goal from −90° to +90° shifts its predicted heading by about 2° ([SOCIALNAV_IO](docs/SOCIALNAV_IO.md)).
- It keeps walking in whatever direction it's already facing, so it drifts to one edge of a sidewalk and stays there. On SidewalkBench's UCLA route 7 the robot kept 61 % of its path on walkable ground and fell 4 times. Once the follower blended in the bearing to a point 4 m ahead on the route, the same run stayed 100 % on the sidewalk with no falls ([DECISIONS #34](docs/DECISIONS.md)).
- It doesn't react to people. With a mannequin, or a real person cut out of a photo, standing 1.5 m ahead, the predicted path still goes straight at them ([DECISIONS #33, #35](docs/DECISIONS.md)).
- The Go2 steps down curbs reliably (36/36 with the policy switch below) but mostly fails to climb back up, so once it's in the road it usually stays there ([DECISIONS #32](docs/DECISIONS.md)).
- Inference runs at about 2.3 Hz on an RTX A5000. The paper reports over 5 Hz.

Older results from procedural scenes (since removed) are in [RESULTS](docs/RESULTS.md).

## How it fits together

```
Isaac Sim (GPU 0) ── ROS 2 Jazzy (localhost) ── socialnav_client ── HTTP ── SocialNav server (GPU 1)
  splat + Go2 + policy     waypoint_follower → /cmd_vel
```

- `sim/go2_sim.py` loads the splat with an invisible collider, runs the Go2 policy and publishes the camera, odometry and episode metrics. The default `--policy auto` uses SidewalkBench's upright policy and hands over to Isaac Lab's rough-terrain policy when ray casts see a step ahead.
- `ros2_ws/` has the SocialNav client, a waypoint follower (pure pursuit, goal alignment, e-stop), an overlay recorder and a topic contract checker.
- `vlm_server/` wraps SocialNav's own model code in a small HTTP server.

[ARCHITECTURE](docs/ARCHITECTURE.md) has the topic table and process layout.

## Running it

You need Linux, two NVIDIA GPUs with about 12 GB free each, an Isaac Sim 6.2 pip install and about 40 GB of disk. Everything installs under the repo directory, without sudo or Docker.

```bash
scripts/init_env.sh                 # writes .env; set ISAACSIM_VENV in it
scripts/setup_vlm_env.sh            # SocialNav env + checkpoint (CKPT_SRC=/local/copy to skip the download)
scripts/setup_ros_env.sh            # ROS 2 Jazzy via RoboStack
scripts/build_ws.sh --test
```

To run a SidewalkBench scene, download `ucla_sidewalk_backward` from [SidewalkBench-GS-Assets](https://huggingface.co/datasets/UCLA-VAIL/SidewalkBench-GS-Assets) into `splats/sidewalkbench/`, convert its mesh and splat as described in [SPLATS](docs/SPLATS.md#sidewalkbench-scenes), then:

```bash
scripts/run_demo.sh sb_ucla_sidewalk_backward_route_7
scripts/run_demo.sh sb_ucla_sidewalk_backward_route_7 --align pure   # SocialNav steering only
scripts/run_demo.sh sb_ucla_sidewalk_backward_route_5 --hd --no-people --no-bag   # 1080p video, slower
scripts/run_batch.sh sb_ucla_sidewalk_backward_route_7 10 --no-record && python3 demos/summarize.py
scripts/shutdown.sh
```

Each run goes to `demos/runs/<scenario>_<time>_s<seed>_<align>/` with `metrics.json`, chase, head-camera and overlay MP4s, a rosbag and a contract check. For your own capture, start from `demos/scenarios/splat_template.yaml` and follow [SPLATS](docs/SPLATS.md). [WATCH_LIVE](docs/WATCH_LIVE.md) covers streaming the sim UI to your laptop.

## Docs

[SPLATS](docs/SPLATS.md) · [ARCHITECTURE](docs/ARCHITECTURE.md) · [DECISIONS](docs/DECISIONS.md) · [SOCIALNAV_IO](docs/SOCIALNAV_IO.md) · [FRAMES](docs/FRAMES.md) · [RESULTS](docs/RESULTS.md) · [WATCH_LIVE](docs/WATCH_LIVE.md)

## License

MIT for the code in this repo. SocialNav, SidewalkBench, Isaac Sim and Isaac Lab are under their own licenses. Their code, checkpoints, policies and scenes are downloaded by the setup scripts and aren't redistributed here.
