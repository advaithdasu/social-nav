"""Rebuild a metrics CSV from runs' metrics.json files (stdlib only).

  python3 demos/rebuild_metrics.py OUT.csv demos/runs/<run1> demos/runs/<run2> ...
"""

import json
import os
import sys

COLS = ["scenario", "seed", "success", "success_loose", "time_to_goal_s", "final_goal_dist_m", "min_goal_dist_m",
        "collisions", "collisions_obstacle", "collisions_pedestrian", "min_ped_dist_m", "min_obstacle_dist_m", "falls",
        "path_length_m", "sim_time_s", "wall_time_s", "end_reason", "mean_inference_latency_ms", "inference_count",
        "run_dir"]


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    with open(out, "w") as fh:
        fh.write(",".join(COLS) + "\n")
        for r in runs:
            r = os.path.abspath(r.rstrip("/"))
            d = json.load(open(os.path.join(r, "metrics.json")))
            d["run_dir"] = r
            fh.write(",".join("" if d.get(c) is None else str(d.get(c)) for c in COLS) + "\n")
    print(f"wrote {out} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
