"""Where and why does the robot leave the sidewalk? For SidewalkBench scenes (needs centerlines.json and the
semantic grid). Run with the VLM env's python (matplotlib), not inside the RoboStack env:

  python demos/sidewalk_offset.py <bag_to_npz output> splats/sidewalkbench/<scene> \
      demos/runs/<run>/scenario_resolved.json <out_prefix>     -> <out_prefix>_report.json, <out_prefix>_sd.png

Everything is put in sidewalk coordinates: s along the SidewalkBench centerline (in the robot's travel
direction) and d, signed lateral offset (left of travel = +). For each SocialNav call we compare where its path
ends (d of the 5th waypoint) with where the robot is and where the goal is."""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ex = np.load(sys.argv[1], allow_pickle=True)
scene = sys.argv[2]
sc = json.load(open(sys.argv[3]))
outp = sys.argv[4]

z = np.load(scene + "/semantic_grid_0p1m.npz")
org, res = z["origin_xy"].astype(float), float(z["resolution_m"][0])
walk = (z["sidewalk"] > 0) | (z["semantic_crosswalk"] > 0)


def is_walk(p):
    j = np.floor((p[..., 0] - org[0]) / res).astype(int)
    i = np.floor((p[..., 1] - org[1]) / res).astype(int)
    ok = (i >= 0) & (i < walk.shape[0]) & (j >= 0) & (j < walk.shape[1])
    out = np.zeros(p.shape[:-1], bool)
    out[ok] = walk[i[ok], j[ok]]
    return out


cl = np.array(json.load(open(scene + "/centerlines.json"))["centerlines"][0]["xy"], float)[:, :2]
start = np.array(sc["robot"]["start"][:2])
goal = np.array(sc["goal"][:2])
# orient the centerline in the travel direction
if np.linalg.norm(cl[0] - start) > np.linalg.norm(cl[-1] - start):
    cl = cl[::-1]
seg = np.diff(cl, axis=0)
seglen = np.linalg.norm(seg, axis=1)
cum = np.concatenate([[0], np.cumsum(seglen)])


def sd(p):
    """(N,2) -> s, d (left +) relative to the oriented centerline."""
    p = np.atleast_2d(p)
    a = cl[:-1][None]
    t = np.clip(((p[:, None] - a) * seg[None]).sum(-1) / np.maximum(seglen ** 2, 1e-9)[None], 0, 1)
    proj = a + t[..., None] * seg[None]
    dist = np.linalg.norm(p[:, None] - proj, axis=-1)
    k = dist.argmin(1)
    n = np.arange(len(p))
    s = cum[k] + t[n, k] * seglen[k]
    cross = seg[k, 0] * (p[:, 1] - cl[k, 1]) - seg[k, 1] * (p[:, 0] - cl[k, 0])
    return s, np.sign(cross) * dist[n, k], k


# sidewalk edges along the centerline: walkable extent along the left normal
nrm = np.stack([-seg[:, 1], seg[:, 0]], 1) / np.maximum(seglen, 1e-9)[:, None]
offs = np.arange(-8, 8.01, 0.1)
edges = []
for k in range(len(seg)):
    pts = cl[k][None] + offs[:, None] * nrm[k][None]
    w = is_walk(pts)
    c = np.argmin(np.abs(offs))
    if not w[c]:
        edges.append((np.nan, np.nan))
        continue
    lo = c
    while lo > 0 and w[lo - 1]:
        lo -= 1
    hi = c
    while hi < len(w) - 1 and w[hi + 1]:
        hi += 1
    edges.append((offs[lo], offs[hi]))
edges = np.array(edges)

odom = ex["odom"]
t, xy = odom[:, 0], odom[:, 1:3]
s_r, d_r, k_r = sd(xy)
on = is_walk(xy)
# drop teleports (respawns): big jumps
jump = np.r_[False, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.5]

P = ex["paths"]
pt = P[:, 0]
pxy = P[:, 1:3]
wend = P[:, -2:]
s_p, d_p, _ = sd(pxy)
s_e, d_e, _ = sd(wend)
# goal per path time
G = ex["goals"]
gidx = np.clip(np.searchsorted(G[:, 0], pt, side="right") - 1, 0, len(G) - 1)
gxy = G[gidx, 1:3]
s_g, d_g, _ = sd(gxy)
reach = np.linalg.norm(wend - pxy, axis=1)
# lateral push of SocialNav's path: d change per metre of along-track progress
ds = s_e - s_p
push = (d_e - d_p)
# heading of path end relative to the sidewalk direction (deg, + = left)
k_p = sd(pxy)[2]
segdir = np.arctan2(seg[k_p, 1], seg[k_p, 0])
ang_path = np.degrees((np.arctan2(wend[:, 1] - pxy[:, 1], wend[:, 0] - pxy[:, 0]) - segdir + np.pi) % (2 * np.pi) - np.pi)
ang_goal = np.degrees((np.arctan2(gxy[:, 1] - pxy[:, 1], gxy[:, 0] - pxy[:, 0]) - segdir + np.pi) % (2 * np.pi) - np.pi)
yaw_rel = np.degrees((P[:, 3] - segdir + np.pi) % (2 * np.pi) - np.pi)

mt, mm = ex["mode_t"], ex["mode"]


def mode_at(tq):
    i = np.clip(np.searchsorted(mt, tq, side="right") - 1, 0, len(mm) - 1)
    return mm[i]


rep = {}
moving = reach > 0.35
rep["socialnav_calls"] = int(len(P))
rep["path_angle_vs_sidewalk_deg"] = {"mean": float(ang_path[moving].mean()), "median": float(np.median(ang_path[moving]))}
rep["goal_angle_vs_sidewalk_deg"] = {"mean": float(ang_goal.mean()), "median": float(np.median(ang_goal))}
rep["robot_yaw_vs_sidewalk_deg"] = {"mean": float(yaw_rel.mean()), "median": float(np.median(yaw_rel))}
rep["path_minus_heading_deg"] = {"mean": float((ang_path - yaw_rel)[moving].mean())}
rep["robot_d"] = {"mean": float(d_r.mean()), "p10": float(np.percentile(d_r, 10)), "p90": float(np.percentile(d_r, 90))}
rep["goal_d"] = {"mean": float(d_g.mean()), "min": float(d_g.min()), "max": float(d_g.max())}
k_all = np.clip(k_r, 0, len(edges) - 1)
rep["sidewalk_width_m"] = float(np.nanmedian(edges[k_all, 1] - edges[k_all, 0]))
rep["sidewalk_edges_median"] = [float(np.nanmedian(edges[k_all, 0])), float(np.nanmedian(edges[k_all, 1]))]
rep["path_end_offsidewalk_frac"] = float(np.mean(~is_walk(wend)))

# off-sidewalk episodes
ents = []
i = 1
while i < len(on):
    if on[i - 1] and not on[i] and not jump[i]:
        j = i
        while j < len(on) and not on[j]:
            j += 1
        t0 = t[i]
        win = (pt > t0 - 4) & (pt <= t0)
        side = "left" if d_r[i] > 0 else "right"
        md = [str(mode_at(x)) for x in np.arange(t0 - 4, t0, 0.2)]
        ents.append({"t": round(float(t0), 1), "dur_s": round(float(t[min(j, len(t) - 1)] - t0), 1),
                     "s": round(float(s_r[i]), 1), "side": side, "d": round(float(d_r[i]), 2),
                     "edges": [round(float(v), 2) for v in edges[min(k_r[i], len(edges) - 1)]],
                     "socialnav_path_angle_prev4s": round(float(ang_path[win].mean()), 1) if win.any() else None,
                     "goal_angle_prev4s": round(float(ang_goal[win].mean()), 1) if win.any() else None,
                     "robot_yaw_prev4s": round(float(yaw_rel[win].mean()), 1) if win.any() else None,
                     "path_end_off_prev4s": round(float(np.mean(~is_walk(wend[win]))), 2) if win.any() else None,
                     "modes_prev4s": {m: md.count(m) for m in set(md)}})
        i = j
    i += 1
rep["entries"] = ents
md = [str(mode_at(x)) for x in t[::5]]
rep["mode_share"] = {m: round(md.count(m) / len(md), 3) for m in set(md)}
json.dump(rep, open(outp + "_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))

# plots
fig, ax = plt.subplots(2, 1, figsize=(14, 9))
a = ax[0]
ks = np.arange(len(edges))
a.fill_between(cum[:-1], edges[:, 0], edges[:, 1], color="0.85", label="sidewalk")
a.plot(s_r[~jump], d_r[~jump], ".", ms=1, color="k", label="robot")
a.plot(s_r[~on], d_r[~on], ".", ms=2, color="r", label="robot off sidewalk")
a.plot(s_e, d_e, "x", ms=3, color="tab:blue", alpha=0.5, label="SocialNav path end")
a.plot(s_g, d_g, "o", ms=4, color="tab:green", label="goal")
a.set_xlim(max(0, s_r.min() - 3), s_r.max() + 5)
a.set_ylim(-8, 8)
a.set_xlabel("s along sidewalk (m)")
a.set_ylabel("d, left + (m)")
a.legend(loc="upper right", fontsize=8)
a = ax[1]
a.plot(pt, ang_path, ".", ms=3, label="SocialNav path angle")
a.plot(pt, yaw_rel, "-", lw=1, label="robot yaw")
a.plot(pt, ang_goal, "-", lw=1, label="goal bearing")
for e in ents:
    a.axvline(e["t"], color="r", lw=0.8)
a.set_ylim(-90, 90)
a.set_xlabel("sim t (s)")
a.set_ylabel("deg rel. to sidewalk dir, left +")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(outp + "_sd.png", dpi=110)
