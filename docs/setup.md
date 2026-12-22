# Setup

Tested on Ubuntu 22.04 with two RTX A5000s. Everything is installed inside this folder and takes about 40 GB.

## Programs

Install these first:

- Isaac Sim 6.2, with pip in its own Python 3.12 environment
- [uv](https://docs.astral.sh/uv/) and [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)

Then:

```bash
cp .env.example .env        # and set ISAACSIM_VENV in it
scripts/setup_vlm.sh        # downloads SocialNav's code and weights
scripts/setup_ros.sh        # ROS 2 Jazzy, and builds the ROS package
```

Spot's walking policy is downloaded from Isaac Lab's assets on the first run. The people need one more step. Isaac Sim's walking animation is made for a different skeleton than its clothed characters, so this converts it once:

```bash
set -a; source .env; set +a
$ISAACSIM_VENV/bin/python sim/retarget_people.py
```

## Scenes

The scans are the ones published with [SidewalkBench](https://huggingface.co/datasets/UCLA-VAIL/SidewalkBench-GS-Assets). They only need to be cropped and converted for Isaac Sim.

| Scenario | Folder in the dataset |
|---|---|
| `city_block` | `9am` |
| `crosswalks` | `beverly_hills_intersection` |
| `residential` | `dark` |
| `hill` | `hill` |

For each scene you want, for example `9am`:

1. Download it.

   ```bash
   uvx --from huggingface_hub hf download UCLA-VAIL/SidewalkBench-GS-Assets --repo-type dataset --include "9am/*" --local-dir splats
   ```

2. Crop the splat to the area around the route. The full scans can use more memory than there is. The hill needs `--radius 18 --min-opacity 0.05 --mid-fraction 0.08`, because Isaac Sim can't load more than about 16.7 million points.

   ```bash
   uv run --with numpy --with scipy --with pyyaml --with plyfile scene_tools/crop_splat.py city_block
   ```

3. Convert it to USD with [3DGRUT](https://github.com/nv-tlabs/3dgrut), in its own environment.

   ```bash
   python -m threedgrut.export.scripts.transcode splats/9am/gs_crop.ply -o splats/9am/scene.usdz --format lightfield
   ```

4. Convert the collision mesh.

   ```bash
   uv run --with usd-core --with trimesh scene_tools/make_collider.py splats/9am
   ```

The routes, pedestrians and object maps for these four scenes are already in `scenarios/`. They were made with `scene_tools/make_scenario.py` and `scene_tools/find_clutter.py`.
