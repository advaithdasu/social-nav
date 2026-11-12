"""Debug: is the goal/history actually reaching SocialNav's action expert?

Loads the model in-process (needs ~8 GB on the chosen GPU), takes one real
CityWalker sample and checks, with fixed flow noise:
  * placeholder tokens <input_pos1..5>, <input_target> are present in input_ids
  * the injected embeddings differ from the plain token embeddings
  * the pooled action feature and final waypoints change when the goal changes
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from socialnav_infer import SocialNavPredictor, default_paths  # noqa: E402


def main():
    ckpt, repo = default_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--model-path", default=ckpt)
    a = ap.parse_args()

    p = SocialNavPredictor(a.model_path, repo, device="cuda:0")
    model, proc = p.m.model, p.m.processor
    rec = json.loads(open(a.jsonl).read().splitlines()[a.sample])
    iw = np.asarray(rec["messages"][1]["input_waypoints"], np.float32)
    imgs = [Image.open(x).convert("RGB").resize(p.image_size) for x in rec["images"]]

    content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": p.prompt}]
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                    add_generation_prompt=True) + "<|im_end|>"
    inputs = proc(text=text, images=imgs, padding=True, return_tensors="pt").to(p.device)
    ids = inputs["input_ids"][0].tolist()
    for tok, tid in p.m.special_token2id.items():
        print(f"token {tok:22s} id={tid}  count_in_input={ids.count(tid)}")

    captured = {}
    orig_pool = model._pool_action_feature

    def pool_hook(h):
        f = orig_pool(h)
        captured["feat"] = f.detach().float().clone()
        return f

    model._pool_action_feature = pool_hook
    orig_enc = model._encode_input_waypoints

    def enc_hook(input_ids, embeds, wps):
        before = embeds.detach().clone()
        out = orig_enc(input_ids, embeds, wps)
        captured["inj_delta"] = float((out.float() - before.float()).abs().sum())
        return out

    model._encode_input_waypoints = enc_hook

    noise = torch.randn(1, model.action_chunk, model.action_dim, generator=torch.Generator().manual_seed(0))

    def run(hist, goal):
        inp = dict(inputs)
        inp["input_waypoints"] = torch.tensor(np.concatenate([hist, goal[None]]), dtype=torch.float32,
                                              device=p.device).unsqueeze(0)
        with torch.no_grad():
            out = model(**inp, train=False, train_branch="fm", num_samples=1,
                        special_token2id=p.m.special_token2id, select_noise=noise.to(p.device))
        return out[0][0].float().cpu().numpy(), captured["feat"], captured.get("inj_delta")

    hist = iw[:5]
    results = {}
    for name, goal in [("orig", iw[5]), ("left90", np.array([-10, 0.0])), ("right90", np.array([10, 0.0])),
                       ("back", np.array([0, -10.0])), ("huge_right", np.array([100, 0.0]))]:
        wp, feat, inj = run(hist, goal.astype(np.float32))
        results[name] = (wp, feat)
        print(f"goal {name:10s} {np.round(goal, 2).tolist()}: inj_delta={inj:.1f} last_wp={np.round(wp[-1], 3).tolist()}")
    f0 = results["orig"][1]
    for k, (wp, f) in results.items():
        print(f"  {k:10s} |feat - feat_orig| = {float((f - f0).norm()):.4f}  (|feat|={float(f0.norm()):.2f})"
              f"  |wp - wp_orig| = {float(np.abs(wp - results['orig'][0]).sum()):.4f}")
    print("input_wp_encoder layer1 weight norm:", float(model.input_wp_encoder.layer1.weight.float().norm()))


if __name__ == "__main__":
    main()
