# Gaussian-splat scenes

The sim's only scene type is a 3D Gaussian splat of a real place. Isaac Sim (5.0 and later, so 6.2 too) renders splats
exported in NVIDIA's NuRec USDZ format as neural volumes. The Go2, its head camera and the optional scripted people are
ordinary USD on top. The splat has no collision, so the robot walks on an invisible ground plane or an invisible
collider mesh.

The SidewalkBench scenes below have run end to end. For a capture of your own, the first run should check these things:

1. The splat shows up in the head camera with the default renderer (`--renderer RaytracedLighting`). If it doesn't,
   try `--renderer PathTracing`, then look at the NuRec rendering settings.
2. Referencing the USDZ under `/World/splat` works. NVIDIA's examples open the USDZ as the whole stage instead. If the
   reference comes up empty, set `scene.prim_path` to the prim that holds the volume.
3. The episode RTF with recording on. It was about 1.0 with the procedural scenes, and a splat costs more to render.

## 1. Capture

* Walk the route the robot will take, with the camera at roughly the Go2 head-camera height. The camera is about 0.7 m
  above the ground while walking (mount `[0.28, 0, 0.45]` on the base). Splats look much worse from viewpoints far from
  the capture path, and a capture at eye height leaves the low view blurry.
* Also cover the places the robot might end up: the lawn next to the sidewalk, the road edge, the far side of the
  crossing. SocialNav drifts, and the robot will see those areas from up close.
* Keep people out of the static capture. Anyone who moves becomes a smear of floaters.
* Put something of known length in the scene (a tape, a 1 m board), or use a capture app that records metric camera
  poses. COLMAP-style reconstructions have arbitrary scale, and the policy, the metrics and SocialNav's `step_scale`
  all assume metres.
* Overcast light and a slow walk help. Keep exposure fixed if the camera lets you.

## 2. Train and export

Train with 3DGRUT (the 3DGUT config) and export USDZ with `export_usdz.enabled=true` and
`export_usdz.apply_normalizing_transform=true`. NVIDIA's NuRec docs cover the same pipeline from phone video. Training
needs its own CUDA environment, which this repo doesn't set up.

For a collider mesh, export a mesh from the reconstruction (nvblox from depth, or a mesh extracted from the splat) and
convert it to USD. A separately produced mesh may not share the splat's scale and origin, especially after the
normalizing transform. That's why `collider_transform` exists.

## 3. Put it on the GPU machine

```bash
rsync -av my_capture/ <host>:<WORK>/splats/my_capture/   # scene.usdz (+ collider.usd)
```

`splats/` is gitignored, and `scripts/sync_to_remote.sh` neither copies nor deletes it.

## 4. Scenario and alignment

Copy `demos/scenarios/splat_template.yaml` to `demos/scenarios/my_capture.yaml` and set `scene.usdz`. Then render
previews without ROS:

```bash
scripts/run_sim.sh my_capture --foreground --preview --no-ros --run-dir demos/runs/preview_my_capture
```

This writes `preview_overview.png`, `preview_topdown.png` and `preview_head.png`. Adjust `scene.transform` until the
world is z-up with the walkable ground at `ground_z` (0 is simplest), +x and +y are where you want them, and one metre
is one metre. The transform is applied as scale, then rotations about world X, Y and Z, then translation. Reconstructions
often come out y-up or y-down and need ±90° about X. The Go2 in the head and overview images is a good scale check:
it's about 0.4 m tall standing.

Then put `robot.start` and `goal` on the route you captured.

## 5. Ground and collider

With only `ground_plane: true`, the robot walks on a flat plane at `ground_z`. Curbs and slopes are only in the
picture, as in the old procedural city. This is the place to start.

With `scene.collider`, every mesh in that file gets a static triangle-mesh collider and is hidden. The sim finds the
ground height under the robot by ray-casting the collider, starting just above the robot's base so trees and signs in
the mesh don't count. The same ray casts look for steps just ahead, where the default `auto` policy hands over from
SidewalkBench's upright policy to Isaac Lab's rough one, which steps down curbs without falling. Climbing a curb
mostly fails with every policy (DECISIONS #32). That height is used for falls, respawns,
people and props. Before physics starts, ray casts don't work, so set `robot.start_z` if the ground under the start
isn't at `ground_z`. Keep `ground_plane: true` under a collider that has holes.

## 6. Regions (walkable vs off-path metrics)

A splat has no labels, so the sidewalk/grass/road metrics need a hand-drawn map. `preview_topdown.json` gives the
pixel-to-world mapping for `preview_topdown.png`. Draw rectangles, polygons or widened polylines in world x, y, and
list which kinds count as walkable:

```yaml
regions:
  default: grass
  walkable: [sidewalk, path, crosswalk]
  shapes:                        # later shapes win where they overlap
    - {kind: road, rect: [-20, -9, 40, -2]}
    - {kind: sidewalk, polygon: [[-20, -2], [40, -2], [40, 1.5], [-20, 1.5]]}
    - {kind: path, points: [[2, 1.5], [2, 10], [8, 14]], width: 2.0}
```

Each run then reports `walkable_frac`, `offpath_m`, `offpath_entries` and the distance per kind in
`extra.region_m`.

## 7. Run

```bash
scripts/run_demo.sh my_capture
scripts/run_demo.sh my_capture --align pure      # SocialNav steering only
```

## SidewalkBench scenes

SidewalkBench (CoRL 2026) publishes 11 scanned sidewalk scenes under the MIT license at
`huggingface.co/datasets/UCLA-VAIL/SidewalkBench-GS-Assets`. Each has a 3DGS `gs.ply`, a collision `mesh.ply`, a
0.1 m semantic grid and routes in `annotation.json`. They are metric and z-up, and the splat, mesh and annotations
share one frame, so `scene.transform` is the identity. The ground isn't at z = 0.

`scripts/import_sidewalkbench.py` converts the mesh to `collider.usdc` and writes one scenario per route
(`demos/scenarios/sb_<scene>_<route>.yaml`), with the route's pedestrians as mannequins and the semantic grid as
`regions.grid`. The splat goes through 3DGRUT's `transcode` script without its coordinate transform. Isaac Sim 6.x
prefers the ParticleField (`--format lightfield`) output over NuRec. The scenarios for `ucla_sidewalk_backward` are
in the repo. The scenario files have to be generated locally, because `sync_to_remote.sh --delete` removes files
written on the remote. SidewalkBench's walking pedestrians steer around the robot with RVO2. Ours follow the centerline
toward the start and back and step aside when the robot is in their way (`pedestrian_yield`, DECISIONS #33). Standing
ones loop an idle clip.

## People and 4D

A static splat has no people, so it tests path following and the visual gap, not social behaviour. Scripted
mannequins (`pedestrians:`) still work on top of a splat, but they look out of place next to real imagery, and
SocialNav doesn't react to them. To check that on a scene:

```bash
scripts/run_sim.sh my_capture --foreground --ped-probe --run-dir demos/runs/pedprobe_my_capture
python vlm_server/probe_people.py demos/runs/pedprobe_my_capture/ped_probe    # with the VLM env and server up
```

The first renders the head camera with no one there and with a person at several spots ahead. The second prints how
far SocialNav's predicted path moves away from the empty-scene path for each spot.

A 4D (dynamic) splat would bring real people. Isaac Sim's NuRec rendering is for static scenes as far as I know, so 4D
would probably need a separate splat renderer feeding the head camera. People replayed from a 4D capture also follow
their recorded paths and won't react to the robot, just like the mannequins. That's worth planning once there's a
capture to work with.
