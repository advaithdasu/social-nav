"""Puts Isaac Sim's walk and idle animations onto its clothed characters. Run once with Isaac Sim's python.

The animations are made for a mannequin whose skeleton (81 joints, Y up) shares no joint names with the clothed
characters' (101 joints, Z up). For every frame, each joint's rotation away from its rest pose is moved into the
other skeleton's axes and applied to the matching joint. Bones that rest in different directions (T-pose or A-pose
arms) are lined up first, and joints without a match keep their rest pose relative to their parent.

Writes sim/people/<character>_{walk,idle}.usda and index.json, which has each clip's length and walking speed.
"""

import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
args, _ = parser.parse_known_args()
sys.argv += ["--portable-root", os.path.join(ROOT, "cache", "kit")]

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu, "multi_gpu": False,
                     "extra_args": ["--/rtx/verifyDriverVersion/enabled=false"]})

import numpy as np
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

OUT = os.path.join(ROOT, "sim", "people")
A = get_assets_root_path()
SRC_SKEL = f"{A}/Isaac/People/Characters/biped_demo/biped_demo_meters.usd"
CLIPS = {"walk": f"{A}/Isaac/People/Animations/stand_walk_loop_in_place.skelanim.usd",
         "idle": f"{A}/Isaac/People/Animations/stand_idle_loop.skelanim.usd"}
CHARACTERS = ["F_Business_02", "F_Medical_01", "M_Medical_01", "female_adult_police_01_new",
              "female_adult_police_02", "female_adult_police_03_new", "male_adult_construction_01_new",
              "male_adult_construction_03", "male_adult_construction_05_new", "male_adult_police_04"]

# source joint -> target joint (leaf names)
MAP = {"Pelvis": "Hip",
       "L_UpLeg": "L_Thigh", "L_LoLeg": "L_Calf", "L_Ankle": "L_Foot", "L_Ball": "L_ToeBase",
       "R_UpLeg": "R_Thigh", "R_LoLeg": "R_Calf", "R_Ankle": "R_Foot", "R_Ball": "R_ToeBase",
       "Spine1": "Waist", "Spine2": "Spine01", "Chest": "Spine02", "Neck1": "NeckTwist01", "Head": "Head",
       "L_Clavicle": "L_Clavicle", "L_UpArm": "L_Upperarm", "L_LoArm": "L_Forearm", "L_Wrist": "L_Hand",
       "R_Clavicle": "R_Clavicle", "R_UpArm": "R_Upperarm", "R_LoArm": "R_Forearm", "R_Wrist": "R_Hand"}
# bones whose rest direction is aligned: (source joint, source child) -> (target joint, target child)
BONES = {}
for s in "LR":
    BONES.update({
        f"{s}_UpLeg": (f"{s}_LoLeg", f"{s}_Calf"), f"{s}_LoLeg": (f"{s}_Ankle", f"{s}_Foot"),
        f"{s}_Ankle": (f"{s}_Ball", f"{s}_ToeBase"),
        f"{s}_Clavicle": (f"{s}_UpArm", f"{s}_Upperarm"), f"{s}_UpArm": (f"{s}_LoArm", f"{s}_Forearm"),
        f"{s}_LoArm": (f"{s}_Wrist", f"{s}_Hand"), f"{s}_Wrist": (f"{s}_MiddleFinger1", f"{s}_Mid1"),
    })


def log(m):
    print(f"[retarget] {m}", flush=True)


def col(m: Gf.Matrix4d) -> np.ndarray:
    """USD row-vector matrix -> 4x4 column-vector numpy matrix."""
    return np.array(m, dtype=np.float64).T


def quat_to_mat(q) -> np.ndarray:
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R: np.ndarray) -> Gf.Quatf:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def orthonormal(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def skeleton(url: str):
    st = Usd.Stage.Open(url)
    for p in st.Traverse():
        if p.IsA(UsdSkel.Skeleton):
            sk = UsdSkel.Skeleton(p)
            joints = [str(j) for j in sk.GetJointsAttr().Get()]
            bind = [col(m) for m in sk.GetBindTransformsAttr().Get()]   # skeleton-space bind pose
            return joints, bind
    raise RuntimeError(f"no skeleton in {url}")


def leaf(j: str) -> str:
    return j.split("/")[-1]


def parents(joints):
    idx = {j: i for i, j in enumerate(joints)}
    return [idx.get(j.rsplit("/", 1)[0], -1) if "/" in j else -1 for j in joints]


def frame_axes(pos: dict, up_from: str, up_to: str, left: str, right: str) -> np.ndarray:
    lft = pos[left] - pos[right]
    up = pos[up_to] - pos[up_from]
    e1 = lft / np.linalg.norm(lft)
    e3 = up - np.dot(up, e1) * e1
    e3 /= np.linalg.norm(e3)
    return np.stack([e1, np.cross(e3, e1), e3], axis=1)   # columns: left, forward, up


def source_globals(clip_url: str, s_joints, s_par):
    st = Usd.Stage.Open(clip_url)
    anim = UsdSkel.Animation(st.GetDefaultPrim())
    a_joints = [str(j) for j in anim.GetJointsAttr().Get()]
    order = [a_joints.index(j) for j in s_joints]
    times = anim.GetRotationsAttr().GetTimeSamples() or [Usd.TimeCode.Default()]
    out = []
    for t in times:
        tr, rot, sc = (anim.GetTranslationsAttr().Get(t), anim.GetRotationsAttr().Get(t), anim.GetScalesAttr().Get(t))
        G = [None] * len(s_joints)
        for i, ai in enumerate(order):
            L = np.eye(4)
            L[:3, :3] = quat_to_mat(rot[ai]) @ np.diag(np.asarray(sc[ai], dtype=np.float64))
            L[:3, 3] = np.asarray(tr[ai], dtype=np.float64)
            G[i] = L if s_par[i] < 0 else G[s_par[i]] @ L
        out.append(G)
    return out, list(times), st.GetTimeCodesPerSecond() or 30.0


def retarget(char: str, clip: str, src):
    s_joints, s_bind, s_par, s_frames, times, tcps = src
    url = f"{A}/Isaac/People/Characters/{char}/{char}.usd"
    t_joints, t_bind = skeleton(url)
    t_par = parents(t_joints)
    s_ix = {leaf(j): i for i, j in enumerate(s_joints)}
    t_ix = {leaf(j): i for i, j in enumerate(t_joints)}
    s_pos = {leaf(j): s_bind[i][:3, 3] for i, j in enumerate(s_joints)}
    t_pos = {leaf(j): t_bind[i][:3, 3] for i, j in enumerate(t_joints)}
    Fs = frame_axes(s_pos, "Pelvis", "Head", "L_UpLeg", "R_UpLeg")
    Ft = frame_axes(t_pos, "Hip", "Head", "L_Thigh", "R_Thigh")
    C = Ft @ Fs.T
    scale = (t_pos["Hip"][2] - min(t_pos["L_Foot"][2], t_pos["R_Foot"][2])) / \
        abs(float(np.dot(Fs[:, 2], s_pos["Pelvis"] - s_pos["L_Ankle"])))
    # per mapped target joint: alignment of its rest bone direction to the source's
    align = {}
    for sj, tj in MAP.items():
        R = np.eye(3)
        if sj in BONES:
            sc_, tc_ = BONES[sj]
            if sc_ in s_pos and tc_ in t_pos:
                R = rot_between(t_pos[tc_] - t_pos[tj], C @ (s_pos[sc_] - s_pos[sj]))
        align[t_ix[tj]] = (s_ix[sj], R)
    t_bind_rot = [orthonormal(b[:3, :3]) for b in t_bind]
    s_bind_rot = [orthonormal(b[:3, :3]) for b in s_bind]
    rel_bind = [None] * len(t_joints)   # bind of each joint relative to its parent
    for i in range(len(t_joints)):
        rel_bind[i] = t_bind[i] if t_par[i] < 0 else np.linalg.inv(t_bind[t_par[i]]) @ t_bind[i]
    hip = t_ix["Hip"]
    sp = s_ix["Pelvis"]
    tr_s, rot_s, sc_s = [], [], []
    for G in s_frames:
        Gt = [None] * len(t_joints)
        for i in range(len(t_joints)):
            if i in align:
                si, R = align[i]
                D = orthonormal(G[si][:3, :3]) @ s_bind_rot[si].T
                M = np.eye(4)
                M[:3, :3] = (C @ D @ C.T) @ R @ t_bind_rot[i]
                if i == hip:
                    M[:3, 3] = t_bind[i][:3, 3] + scale * (C @ (G[sp][:3, 3] - s_bind[sp][:3, 3]))
                else:
                    P = Gt[t_par[i]]
                    M[:3, 3] = (P @ rel_bind[i])[:3, 3]
                Gt[i] = M
            else:
                Gt[i] = rel_bind[i] if t_par[i] < 0 else Gt[t_par[i]] @ rel_bind[i]
        trs, rots = [], []
        for i in range(len(t_joints)):
            L = Gt[i] if t_par[i] < 0 else np.linalg.inv(Gt[t_par[i]]) @ Gt[i]
            trs.append(Gf.Vec3f(*[float(v) for v in L[:3, 3]]))
            rots.append(mat_to_quat(orthonormal(L[:3, :3])))
        tr_s.append(Vt.Vec3fArray(trs))
        rot_s.append(Vt.QuatfArray(rots))
        sc_s.append(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(t_joints)))
    path = os.path.join(OUT, f"{char}_{clip}.usda")
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    st.SetTimeCodesPerSecond(tcps)
    st.SetStartTimeCode(times[0])
    st.SetEndTimeCode(times[-1])
    anim = UsdSkel.Animation.Define(st, "/Anim")
    st.SetDefaultPrim(anim.GetPrim())
    anim.CreateJointsAttr().Set(Vt.TokenArray(t_joints))
    ta, ra, sa = anim.CreateTranslationsAttr(), anim.CreateRotationsAttr(), anim.CreateScalesAttr()
    for k, t in enumerate(times):
        ta.Set(tr_s[k], t)
        ra.Set(rot_s[k], t)
        sa.Set(sc_s[k], t)
    st.GetRootLayer().Save()
    log(f"{char} {clip}: {len(times)} frames, scale {scale:.3f} -> {path}")


def clip_speed(frames, s_joints, s_bind, tcps) -> float:
    """Walking speed an in-place clip represents: how fast the planted (lower) foot slides backwards."""
    ix = {leaf(j): i for i, j in enumerate(s_joints)}
    pos = {leaf(j): s_bind[i][:3, 3] for i, j in enumerate(s_joints)}
    F = frame_axes(pos, "Pelvis", "Head", "L_UpLeg", "R_UpLeg")
    fwd, up = F[:, 1], F[:, 2]
    la = np.array([[G[ix["L_Ankle"]][:3, 3] @ fwd, G[ix["L_Ankle"]][:3, 3] @ up] for G in frames])
    ra = np.array([[G[ix["R_Ankle"]][:3, 3] @ fwd, G[ix["R_Ankle"]][:3, 3] @ up] for G in frames])
    planted = np.where(la[:, 1:2] < ra[:, 1:2], la, ra)[:, 0]
    v = -np.diff(planted) * tcps
    return float(np.median(np.abs(v[np.abs(v) < 5.0])))


def main():
    os.makedirs(OUT, exist_ok=True)
    s_joints, s_bind = skeleton(SRC_SKEL)
    s_par = parents(s_joints)
    index = {"characters": CHARACTERS, "clips": {}}
    for clip, url in CLIPS.items():
        frames, times, tcps = source_globals(url, s_joints, s_par)
        index["clips"][clip] = {"loop_s": (times[-1] - times[0]) / tcps}
        if clip == "walk":
            index["clips"][clip]["speed_mps"] = clip_speed(frames, s_joints, s_bind, tcps)
        for char in CHARACTERS:
            retarget(char, clip, (s_joints, s_bind, s_par, frames, times, tcps))
    with open(os.path.join(OUT, "index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    app.close()


if __name__ == "__main__":
    main()
