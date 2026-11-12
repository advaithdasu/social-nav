"""Real-person version of a --ped-probe directory (VLM env: torchvision, CPU is fine).

  python vlm_server/make_cutout_probe.py demos/runs/<run>/ped_probe <photos_dir> <out_root>
  python vlm_server/probe_people.py <out_root>/<person>          # for each person

Cuts people out of real photos (torchvision Mask R-CNN, CPU), then for each photo person writes
<out_root>/<person>/ : the probe's empty shot (00_none.png) with the person pasted where the mannequin stood in
each shot (same spot, 1.75 m tall). The index.json is copied,
so vlm_server/probe_people.py runs on the result unchanged."""
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

probe, photos, out_root = sys.argv[1:4]
idx = json.load(open(os.path.join(probe, "index.json")))
cam = json.load(open(os.path.join(probe, "camera.json")))
f_px = cam["width"] / 2 / np.tan(np.radians(cam["hfov_deg"]) / 2)
mount_x = cam["mount"][0]
CAM_H, PERSON_H = 0.85, 1.75

# where each shot's mannequin stands, in pixels
boxes = {}
for s in idx["shots"]:
    if s["ego_xy"] is None:
        continue
    # pinhole projection (f = (W/2) / tan(hfov/2)); camera CAM_H above the person's ground, person PERSON_H tall.
    # CAM_H = 0.85 m was read off the mannequin at 2.5 m (feet at row 362, head at row 98 in 02_x2.5_y+0.0.png).
    px, py = s["ego_xy"]
    depth = px - mount_x
    u = cam["width"] / 2 - f_px * py / depth
    v_foot = cam["height"] / 2 + f_px * CAM_H / depth
    h = f_px * PERSON_H / depth
    x0, x1, y0, y1 = round(u - h / 4), round(u + h / 4), round(v_foot - h), round(v_foot)
    boxes[s["image"]] = (x0, y0, x1, y1)
    print(s["image"], "mannequin box", boxes[s["image"]])

w = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
model = maskrcnn_resnet50_fpn_v2(weights=w).eval()
cutouts = []
for f in sorted(os.listdir(photos)):
    img = Image.open(os.path.join(photos, f)).convert("RGB")
    with torch.no_grad():
        o = model([w.transforms()(img)])[0]
    W, H = img.size
    for k in range(len(o["labels"])):
        if o["labels"][k] != 1 or o["scores"][k] < 0.9:
            continue
        x0, y0, x1, y1 = o["boxes"][k].round().int().tolist()
        if y1 - y0 < 250 or y0 < 3 or y1 > H - 3 or (y1 - y0) < 1.8 * (x1 - x0):
            continue                                 # want whole, upright, reasonably large people
        m = (o["masks"][k, 0] > 0.5).numpy()
        rgba = np.dstack([np.asarray(img), (m * 255).astype(np.uint8)])[y0:y1, x0:x1]
        name = f"{os.path.splitext(f)[0][:24]}_{k}"
        cutouts.append((name, Image.fromarray(rgba, "RGBA")))
        print("cutout", name, rgba.shape)

base = Image.open(os.path.join(probe, "00_none.png")).convert("RGB")
for name, cut in cutouts:
    od = os.path.join(out_root, name)
    os.makedirs(od, exist_ok=True)
    shutil.copy(os.path.join(probe, "index.json"), od)
    base.save(os.path.join(od, "00_none.png"))
    cut.save(os.path.join(od, "cutout.png"))
    for s in idx["shots"]:
        if s["ego_xy"] is None:
            continue
        x0, y0, x1, y1 = boxes[s["image"]]
        h = y1 - y0
        c = cut.resize((max(1, round(cut.width * h / cut.height)), h), Image.LANCZOS)
        im = base.copy()
        im.paste(c, (round((x0 + x1) / 2 - c.width / 2), y1 - h), c)
        im.save(os.path.join(od, s["image"]))
print("wrote", len(cutouts), "probe dirs under", out_root)
