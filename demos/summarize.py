"""Aggregate demos/metrics.csv (+ each run's analysis.json) into markdown tables.

  python3 demos/summarize.py [demos/metrics.csv]     (stdlib only)
"""

import csv
import json
import os
import statistics as st
import sys
from collections import defaultdict


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "metrics.csv")
    rows = list(csv.DictReader(open(path)))
    groups = defaultdict(list)
    for r in rows:
        align = "pure" if r["run_dir"].endswith("_pure") else "align"
        a = {}
        ap = os.path.join(r["run_dir"], "analysis.json")
        if os.path.exists(ap):
            a = json.load(open(ap))
        r["_a"] = a
        groups[(r["scenario"], align)].append(r)

    print("| scenario | follower mode | runs | success 1 m | success 3 m & <3 coll | mean time-to-goal (s) | "
          "collisions / run | min ped dist (m) | falls | SocialNav steering share | waypoints within 20° of goal | "
          "inference latency p50 (ms) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (sc, al), rs in sorted(groups.items()):
        n = len(rs)
        succ = sum(r["success"] == "True" for r in rs)
        loose = sum(r["success_loose"] == "True" for r in rs)
        ttg = mean([f(r["time_to_goal_s"]) for r in rs])
        coll = mean([f(r["collisions"]) for r in rs])
        mped = [f(r["min_ped_dist_m"]) for r in rs if f(r["min_ped_dist_m"]) is not None]
        falls = sum(int(float(r["falls"] or 0)) for r in rs)
        follow = mean([r["_a"].get("mode_share", {}).get("follow") for r in rs])
        w20 = mean([r["_a"].get("waypoint_vs_goal_bearing_deg", {}).get("share_within_20deg") for r in rs])
        lat = mean([r["_a"].get("latency_ms", {}).get("p50") for r in rs])
        print(f"| {sc} | {al} | {n} | {succ}/{n} | {loose}/{n} | {fmt(ttg, 1)} | {fmt(coll)} | "
              f"{fmt(min(mped)) if mped else '–'} | {falls} | {fmt(follow * 100 if follow is not None else None, 0)} % | "
              f"{fmt(w20 * 100 if w20 is not None else None, 0)} % | {fmt(lat, 0)} |")
    print()
    print("| run | success | end reason | t (s) | final dist (m) | collisions | min ped (m) | falls | follow share |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        fs = r["_a"].get("mode_share", {}).get("follow")
        print(f"| {os.path.basename(r['run_dir'])} | {r['success']} | {r['end_reason']} | {fmt(f(r['sim_time_s']), 1)} | "
              f"{fmt(f(r['final_goal_dist_m']))} | {r['collisions']} | {r['min_ped_dist_m'] or '–'} | {r['falls']} | "
              f"{fmt(fs * 100 if fs is not None else None, 0)} % |")


if __name__ == "__main__":
    main()
