# SocialNav on a simulated Spot

This project runs [SocialNav](https://github.com/AMAP-EAI/SocialNav), a vision-language-action model (VLA) for navigation, on a simulated Boston Dynamics Spot. The robot walks through 3D scans of real streets in Isaac Sim, with animated pedestrians on the sidewalk. SocialNav looks at the robot's camera and suggests where to go, and a local planner I wrote takes it around people and things lying on the ground.

![Spot walks past some litter, waits behind a slow pedestrian while another one passes, and then overtakes](docs/images/demo.webp)

*Figure 1. 15 seconds of a 175 m walk around a city block. The pedestrians don't make way for the robot. The small picture is the robot's camera with SocialNav's suggested paths in grey.*

![Spot passes people on a crosswalk, on a residential street and on a hill](docs/images/places.webp)

*Figure 2. The same setup in three other places: crosswalks in Beverly Hills, a residential street and a hill.*

## 1. Overview

SocialNav's authors tested it on a real robot dog. I wanted to try it in simulation, where I can place the pedestrians myself and repeat a run. I didn't train any models or scan any streets for this. The model, the scans and the walking policy are other people's work:

| What | Where it comes from |
|---|---|
| Navigation model | [SocialNav](https://github.com/AMAP-EAI/SocialNav) (Chen et al.), code and released weights |
| Street scans | [SidewalkBench](https://huggingface.co/datasets/UCLA-VAIL/SidewalkBench-GS-Assets) (Liu et al., UCLA): Gaussian splats, collision meshes, sidewalk maps and centerlines |
| Walking policy | [Isaac Lab](https://github.com/isaac-sim/IsaacLab)'s pretrained reinforcement learning policy for Spot |
| Simulator, Spot model, characters and their animations | NVIDIA Isaac Sim 6.2 |
| Converting splats for Isaac Sim | [3DGRUT](https://github.com/nv-tlabs/3dgrut) |

What I did was get these running together:

1. Wrote the simulation, the ROS 2 nodes and the server that connect SocialNav to the robot (section 2.1).
2. Found and worked around a bug in how SocialNav's released code loads its weights, which left part of the model random (section 2.2).
3. Added a local planner, because the model slows down for people but hardly steers around them (section 2.3).
4. Removed the limp from the walking policy without retraining it (section 2.4).

## 2. How it works

```
Isaac Sim  -- camera, position, goal -->  SocialNav client  -- images, goal -->  SocialNav server
    ^                                            |          <--   8 paths   --
    |                                            v
    +------ velocity ------ path follower <-- local planner
```

The simulator, the ROS 2 nodes and the model run as separate programs, because the model needs a different Python version.

### 2.1 Running SocialNav

SocialNav is Qwen2.5-VL-3B with an action head that outputs a path instead of text. I use the released `SocialNav-Qwen2.5-VL-SAFE-GRPO` weights as they are, behind a small HTTP server ([`vlm_server/`](vlm_server)). Each request from the ROS client ([`client_node.py`](ros2_ws/src/socialnav_ros/socialnav_ros/client_node.py)) has:

- five camera images taken one second apart
- the robot's position at each of them, relative to where it is now
- a goal 4 m further along the route

The positions are converted to SocialNav's axes and to steps of 0.5 m. The release doesn't include the text prompt, so I wrote one following the paper.

The answer is a path of five waypoints. The action head makes it by flow matching from random noise, so one pass through the large vision-language part can give several paths cheaply. I draw eight and take their median direction, pulled 30% toward the goal. The local planner turns that into a path, and the path follower turns the path into forward and turning speeds for the walking policy.

### 2.2 Loading SocialNav correctly

At first the robot drifted to one side, and to a different side after every restart of the server. The paths were always about 0.7 m long, and stayed almost the same when I mirrored the images or moved the goal.

The cause was that SocialNav's model class re-initializes part of its action head after the checkpoint has been read. 43 tensors ended up with random values, different every time. Copying them from the checkpoint again fixes it (`restore_action_head` in [`vlm_server/model.py`](vlm_server/model.py)). After that the paths are 2 to 3 m long and follow the goal. On 11 recorded requests, mirroring the goal now changes the average direction from 4° right to 14° left.

### 2.3 Local planner

With the weights fixed, SocialNav mostly stays on the sidewalk and shortens its path when someone is in front of the robot, but it barely turns to go around them. I first tried scoring the eight paths by how close they come to people and following the best one. In a crowded test scene that gave 13 contacts over four runs, compared to 17 over four runs of always following the first path, which is too small a difference to say that it helps. The paths are usually within about 13° of each other, so often none of them goes around the person.

The planner in [`planner.py`](ros2_ws/src/socialnav_ros/socialnav_ros/planner.py) makes its own candidates instead. Each one moves over to some distance from the middle of the sidewalk and continues from there, at one of three speeds. All of them are simulated 4.5 seconds ahead, with people assumed to keep walking the way they are, and scored on:

- distance to people, things on the ground and the edge of the sidewalk
- how far they are from the direction SocialNav asked for
- how much they change the previous plan, and how slow they are

If nothing is in the way, the robot goes where SocialNav wants. If every option would run into someone, it stops and waits.

![The robot's camera with the sampled and planned paths drawn on it](docs/images/planner.jpg)

*Figure 3. The robot's camera while it passes between two people and then goes around a man at the corner. SocialNav's paths are grey, the planner's path is orange, and the green triangle is the goal. The corner shows the same from above, with people in red.*

The planner gets the positions of people from the simulator. The things on the ground come from a map made beforehand from the scan, by looking for solid points just above the ground.

### 2.4 Walking policy

Spot's legs are controlled by a neural network trained with reinforcement learning (PPO). It was trained by the Isaac Lab developers, not by me. 50 times per second it gets the robot's velocity, tilt and joint states and the speed it should walk at, and outputs targets for the 12 joints. SocialNav and the planner only decide that speed.

The version that ships with Isaac Sim limps: at 1 m/s it lifts one front foot 7 cm and the other almost 10 cm. Its training rewards diagonal legs moving together, but nothing in it asks for left and right to match. [Mittal et al.](https://arxiv.org/abs/2403.04359) describe the same problem and use the symmetry during training.

I averaged the policy with its own mirror image instead, which needs no training ([`spot_policy.py`](sim/spot_policy.py)). The robot's state is mirrored left to right, passed through the network, and the resulting action is mirrored back. Of the four published Spot policies I tried this on in MuJoCo, three fell over, but the one from Isaac Lab 6.0 works. In Isaac Sim its left and right steps differ by about 1%. It can't turn on the spot or walk slower than 0.5 m/s, so the robot turns by walking in an arc.

## 3. Results

I tested four scenes with a walking speed of up to 1.4 m/s. The pedestrians keep to their own path, and only stop if the robot is right in front of them.

![Spot passing pedestrians in the four scenes](docs/images/scenes.jpg)

*Figure 4. The four scenes: city block, crosswalks, residential street and hill.*

| Scene | Length | People | Time | Contacts | Closest person | Closest object | On sidewalk |
|---|---|---|---|---|---|---|---|
| City block | 175 m | 10 | 131 s | 0 | 0.98 m | 0.35 m | 99.9% |
| Crosswalks | 97 m | 9 | 75 s | 0 | 0.99 m | 0.51 m | 98.7% |
| Residential | 100 m | 6 | 74 s | 0 | 0.92 m | 0.32 m | 100% |
| Hill | 100 m | 8 | 73 s | 0 | 0.96 m | 0.45 m | 100% |

The robot reached the goal in all four without falling. Distances are from the robot's center, to the center of a person or the edge of an object. A contact is anything closer than 0.8 m to a person, which is about where Spot's body would touch them.

I ran the city block two more times with the same settings. The robot arrived both times (133 s and 132 s) without touching anyone, and the closest it came to a person was 0.89 m and 0.94 m. In one of them it passed a piece of litter at 0.20 m, which is close enough that a foot may have touched it. A second run of the crosswalks gave almost the same numbers as the first.

On an RTX A5000, a request to SocialNav for eight paths takes between 0.4 and 0.65 s. The simulation runs at about 0.2 times real time, so the robot gets more decisions per second than it would in real life.

## 4. Limitations

- One to three runs per scene show that the setup works in these places, but not how often it would fail.
- I picked the routes and the places where the robot meets people so that there is enough room to pass. Most of these sidewalks are only 1.5 m wide, and I dropped a fifth scene because the robot spent too much of it waiting.
- The robot doesn't detect people or objects itself. On a real robot this would need a detector and a tracker.
- Things lower than 9 cm, like flat paper, aren't in the map, so the robot can step on them.

## 5. Running it

You need Linux, two NVIDIA GPUs with about 12 GB of free memory each, and Isaac Sim 6.2. [docs/setup.md](docs/setup.md) explains the installation and how to download and prepare the scenes. After that:

```bash
scripts/run_demo.sh city_block          # or crosswalks, residential, hill
scripts/run_demo.sh city_block --hd     # record in 1080p, takes longer
```

This starts everything, waits until the robot arrives, and writes the video and metrics to `runs/`. With `--no-planner` the robot follows SocialNav's paths directly.

The tests don't need a GPU, Isaac Sim or ROS:

```bash
pip install numpy pyyaml pytest
python -m pytest tests
```

## 6. Code

```
sim/            simulator: scene, robot, pedestrians, cameras, metrics
ros2_ws/        ROS 2 package: SocialNav client, local planner, path follower, video overlay
vlm_server/     loads SocialNav and serves it over HTTP
scenarios/      routes, pedestrians and maps of things on the ground
scene_tools/    scripts that made the scenarios and prepare the scans
scripts/        setup and running
```

## References

- Chen et al., [SocialNav: Training Human-Inspired Foundation Model for Socially-Aware Embodied Navigation](https://arxiv.org/abs/2511.21135), 2025. [Code and weights](https://github.com/AMAP-EAI/SocialNav), Apache 2.0
- Liu et al., [SidewalkBench: Benchmarking Visual Navigation on Urban Sidewalks](https://arxiv.org/abs/2606.16953), 2026. [Scans](https://huggingface.co/datasets/UCLA-VAIL/SidewalkBench-GS-Assets), MIT
- Mittal et al., [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/abs/2511.04831), 2025. [Code](https://github.com/isaac-sim/IsaacLab), BSD 3-Clause
- Mittal et al., [Symmetry Considerations for Learning Task Symmetric Robot Policies](https://arxiv.org/abs/2403.04359), 2024
- NVIDIA, [3DGRUT](https://github.com/nv-tlabs/3dgrut), Apache 2.0

The code in this repo is under the MIT license. The models, scans and Isaac Sim assets have their own licenses and aren't included; the setup scripts and instructions download them from their sources. The routes and object maps in `scenarios/` were made from SidewalkBench's data, and the pictures above show its scans.
