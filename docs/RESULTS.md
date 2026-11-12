# Results (2026-11-10, 2× RTX A5000)

All of these runs used the procedural plaza and city scenes, which have since been removed in favour of Gaussian
splats (DECISIONS #31). The scenario names below no longer exist in `demos/scenarios/`. The numbers stay as a record.

## Update: upright gait, real-time sim, city scenarios (first runs)

Changes (docs/DECISIONS.md #27–#29). The Go2 now runs Isaac Lab's flat-terrain checkpoint: base 0.27 m walking and
0.33 m standing in Gate 2, against 0.13–0.16 / 0.23 m with the bundled policy, which was trained on rough terrain.
The sim renders only when a camera needs a frame and runs CPU PhysX with Fabric. Episode RTF went from 0.26–0.30 to
**0.97–1.00 with recording on**, and the default cap stops it at real time. The follower allows 1.0 m/s.
New `city_*` scenarios: sidewalks, lawn, roads and crosswalks, with surface-use metrics.

| scenario (seed 0, `align`) | result | final dist (m) | collisions | min person dist (m) | paved_frac | grass / road (m) | RTF |
|---|---|---|---|---|---|---|---|
| city_sidewalk (people on a 3.5 m sidewalk), run 1 ‡ | timeout | 1.85 | 0 | 2.71 | 0.15 | 0 / **27.9** | 0.70 |
| city_sidewalk, run 2 | timeout | 4.15 | 0 | 1.96 | 0.18 | 0 / **24.6** | 0.97 |
| city_corner (lawn shortcut vs paved way) ‡ | success, 84 s | 0.99 | 2 (props) | 2.93 | 0.54 | **13.6** / 0 | 0.66 |
| city_crosswalk (jaywalk vs zebra) | timeout | 8.78 | 0 § | 1.21 | 0.46 | 1.2 / **7.3** | 1.00 |

‡ Earlier code: GPU PhysX, and run 1 captured images at 5 Hz (fixed). § The robot ended pressed against a building
wall. Buildings were not yet in the collision check (fixed since), so this run now counts 1.

What it shows: the city layout makes SocialNav's known rightward drift (−7° mean waypoint heading) a
path-following failure. On the sidewalk the robot leaves the paving within a few metres and walks along the
road. With a goal across the lawn, the `align` heuristic takes the straight line over the grass. At the street
crossing it jaywalks diagonally. No run stayed on the paving. These are single runs, before any tuning.

---

Setup for everything below: bundled policy, Isaac Sim 6.2 headless on GPU 0 (RTF ≈ 0.3), SocialNav Qwen2.5-VL SAFE-GRPO server on GPU 1,
ROS 2 Jazzy stack. Defaults: follower `align` mode, `step_scale` 0.5 m, history spacing 1 s, max 0.5 m/s.
Success = within 1 m of the goal (the paper's benchmark uses 3 m and < 3 collisions, also reported).
Every run passed the topic-contract check. Raw data: `demos/metrics.csv` (rebuilt from each run's
`metrics.json` by `demos/rebuild_metrics.py`), per-run `analysis.json` from the rosbag.

## Summary

| scenario | follower mode | runs | success 1 m | success 3 m & < 3 coll | mean time-to-goal (sim s) | collisions / run | min person dist (m) | falls | time SocialNav steered | waypoints within 20° of goal bearing | latency p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_floor (goal 10 m ahead) | align | 10 | **10/10** | 10/10 | 27.3 | 0.00 | – | 0 | 68 % | 6 % | 415 |
| open_floor | pure | 3 | 0/3 | 0/3 | – | 0.00 | – | 0 | 99 % | 11 % | 418 |
| static_obstacles (2 shrubs + tree, goal 12 m) | align | 3 | 0/3 | 0/3 | – | 1.00 | – | 0 | 91 % | 72 % | 425 |
| pedestrians (crossing / oncoming / parallel) | align | 5 | **5/5** | 5/5 | 31.8 | 0.00 | 1.26 | 0 | 72 % | 6 % | 416 |
| pedestrians_head_on (oncoming on the line + one standing near it) | align | 2 | 2/2 | 2/2 | 31.4 | 0.00 | 1.25 | 0 | 76 % | 17 % | 416 |
| pedestrian_on_path (person standing on the robot's usual path) | align | 1 | 1/1 † | 1/1 | 25.6 | **1.00** | **0.16** | 0 | 76 % | 17 % | 416 |

"Time SocialNav steered" is the share of sim time the follower spent in `follow` mode, steering by SocialNav's
waypoints. The rest is `align`, which rotates toward the goal when its bearing is above 35°, plus a few seconds
`disabled` at start-up.

† "Success" only measures reaching within 1 m. The robot walked *through* the person (people have no physics
body), and the collision is counted separately.

**Gate 5:** scenario 1 passes (10/10 ≥ 8/10). Scenarios 2 and 3 run end to end with metrics, MP4s and rosbags.
Scenario 2 fails (3/3 collisions). Scenario 3 succeeds, but only because the people never came close (see below).

## What the numbers say

1. **SocialNav alone does not reach goals here.** In `pure` mode all 3 runs failed and ended 10.8–11.5 m from a goal
   10 m away. The model's waypoints carry a steady rightward bias of −10…−14° (σ ≈ 4.5°) and barely respond to the
   goal input (see `docs/SOCIALNAV_IO.md`: a ±90° goal sweep changes the heading by ≲ 2°). Our sanity check on
   real CityWalker images showed the same +10° model-frame bias, so this isn't a frame-convention bug.
2. **The `align` heuristic makes goal-reaching reliable.** SocialNav steers about 70 % of the time, and the robot
   reaches the goal in all 15 open-floor and pedestrian runs. Count this success as the hybrid system's, not
   SocialNav's alone.
3. **Static obstacles: collisions in 3/3 runs.** The robot rounds the first shrub (its rightward drift happens to
   help), then walks into the second shrub and stays pressed against it until timeout. SocialNav keeps
   predicting ~0.7 m of forward motion while touching the obstacle, so the stop rule (path < 0.35 m) never
   triggers. With flat-colored primitive boxes (an earlier variant, two runs, excluded from the table) it also
   collided. Realistic vegetation did change its outputs: waypoints pointed within 20° of the goal 72 % of the
   time, against ~1 % with boxes. It still didn't avoid the obstacle.
4. **Pedestrians: 0 collisions in the scripted scenario, but no evidence of social reasoning.** Waypoint statistics with people in view
   (reach 0.86 m, heading −10.7°) match the empty plaza, and no `model_stop` occurred. The scripted paths simply
   never forced a close encounter (closest approach 1.26 m). The diagnostic scenarios below test this directly:
   with a person standing on its path, the robot walks through them.
5. **Locomotion was solid once adapted.** 0 falls in 24 runs. This needed the `GaitShaper` (docs/DECISIONS.md #7).
6. **Latency:** 415–425 ms per SocialNav call (p50; p90 ≈ 450 ms), i.e. ~2.3 Hz wall-clock. At RTF 0.3 that's
   ≈ 7 Hz in sim time, which favours the model: on a real robot at 2.3 Hz it would react 3× more slowly.

## Does SocialNav react to people? (diagnostic scenarios)

* `pedestrians_head_on`: a person walks head-on along the start→goal line, another stands at (7, −0.5).
  Both runs succeed without collision (closest approach 1.25 m), but the robot's trajectory is almost identical
  to the empty plaza (y ≈ −1.7 m at x ≈ 6.5 m in both): the same rightward drift carries it past.
* `pedestrian_on_path`: a person stands exactly on that drift path, at (6.5, −1.7). The robot **walks through
  them** (closest 0.16 m, 1 collision). The person fills the camera view for several seconds
  (`overlay.mp4`), yet SocialNav keeps predicting ~0.8 m of straight-ahead motion and never triggers the stop
  rule.

**Conclusion:** in this setup (released Qwen2.5-VL SAFE-GRPO checkpoint, our prompt, Isaac RTX imagery of a
procedural plaza with mannequin pedestrians), SocialNav does not show socially-aware avoidance or goal-directed
steering. Its outputs are dominated by a near-constant short, slightly-right trajectory. Plausible causes, in rough
order of likelihood: (1) the unpublished training prompt and input format (history spacing, `step_scale`, image
count/size) differ from what we feed; (2) sim-to-real appearance gap (untextured mannequins, procedural scene);
(3) the camera differs from the training rigs (height 0.6 m, 90° HFOV vs SocNav's 0.65 m / ~110°). The cheapest
next steps are a prompt/scale sweep on the CityWalker benchmark, which has ground truth, before more sim work,
and trying photoreal people (Reallusion characters with IRA retargeting).


## Recorded demos (MP4 + rosbag)

| scenario | run | outcome |
|---|---|---|
| open_floor | `demos/runs/open_floor_20261110_170929_s0_align` | success, 26.3 s |
| static_obstacles | `demos/runs/static_obstacles_20261110_153650_s0_align` | timeout, 1 collision (pressed against shrub) |
| pedestrians | `demos/runs/pedestrians_20261110_160731_s0_align` | success, 31.3 s, min person dist 1.68 m |
| pedestrians_head_on | `demos/runs/pedestrians_head_on_20261110_171305_s0_align` | success, 31.3 s, min person dist 1.27 m |
| pedestrian_on_path | `demos/runs/pedestrian_on_path_20261110_171830_s0_align` | reached goal but walked through the person (0.16 m) |

Each run directory has `chase.mp4` (third person), `head.mp4` (robot camera), `overlay.mp4` (robot camera with
SocialNav's waypoints and a top-down inset), `demo_side_by_side.mp4`, `bag/` (mcap), `metrics.json`,
`analysis.json`, `contract.txt` and logs.

## Excluded runs (bugs found during bring-up, kept on disk for reference)

| run | reason |
|---|---|
| `open_floor_20261110_151432_s0_align` | valid success, but predates the follower stop rule and the chase-cam fix; re-recorded |
| `open_floor_20261110_155506_s0_align`, `…160527_s1_align` | `--no-record` passed an empty `record_dir:=` → ROS stack failed to launch (fixed) |
| `pedestrians_20261110_154557_s0_align` | kinematic RigidBody let PhysX pin all pedestrians at the origin, trapping the robot (fixed) |
| `static_obstacles_20261110_151826_s0_align`, `…152743_s0_align` | primitive box obstacles (replaced by vegetation); both collided and timed out |

## Gaps

* Inference runs at ~2.3 Hz, not the ≥ 5 Hz the paper reports. Tried: smaller images (448×336). Not tried:
  flash-attn (would need a source build) and fewer images.
* SocialNav itself is only weakly goal-conditioned with the public checkpoints and our (necessarily guessed) prompt.
  The authors' inference prompt isn't published; with it, behaviour might differ.
* RViz can't run headless here; the config ships, and the overlay MP4 is the visual substitute.
