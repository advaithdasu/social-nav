"""Loads SocialNav and predicts paths with it.

Uses the model class from SocialNav's own evaluation code. Paths are in SocialNav's frame: X right, Y forward, origin
at the robot, in steps (0.5 m here, see step_scale in the ROS client).
"""

import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOCIALNAV_REPO = os.path.join(ROOT, "third_party", "SocialNav")
CHECKPOINT = os.path.join(ROOT, "checkpoints", "SocialNav-Qwen2.5-VL-SAFE-GRPO")

# SocialNav's release doesn't include the prompt. This one follows the paper, and the <...> tokens are where the model
# inserts the positions.
PROMPT = (
    "You are a quadruped robot dog navigating in a real-world urban environment. "
    "The positive Y direction corresponds to forward, and the positive X direction corresponds to right. "
    "The history and current positions are <input_pos1>, <input_pos2>, <input_pos3>, <input_pos4>, <input_pos5>, "
    "and the goal position is <input_target>, together with the corresponding observation images in the same order. "
    "Predict the next 5 waypoints toward the goal while following social norms."
)
IMAGE_SIZE = (448, 336)     # smaller images are faster

ACTION_HEAD = ("query_action", "query_multihead", "flow_matching_model.", "input_wp_encoder.")


def restore_action_head(model, checkpoint):
    """Copy the action head's weights from the checkpoint again, and return the names of those that were wrong.

    SocialNav's model class re-initialises part of its action head after the checkpoint has been read: 43 tensors end
    up random, and different every time the model is loaded. The predicted paths then hardly depend on the images or
    the goal.
    """
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        weight_files = json.load(f)["weight_map"]
    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    restored = []
    with torch.no_grad():
        for name, tensor in tensors.items():
            if not name.startswith(ACTION_HEAD):
                continue
            with safe_open(os.path.join(checkpoint, weight_files[name]), "pt") as f:
                saved = f.get_tensor(name).to(tensor)
            if not torch.equal(saved, tensor):
                tensor.copy_(saved)
                restored.append(name)
    return restored


class SocialNav:
    def __init__(self, checkpoint=CHECKPOINT, device="cuda:0"):
        sys.path.insert(0, SOCIALNAV_REPO)
        from utils.citywalker import SocialNavModel

        self.m = SocialNavModel(checkpoint, device=device, flow_steps=5)
        restored = restore_action_head(self.m.model, checkpoint)
        print(f"restored {len(restored)} action head tensors from the checkpoint", flush=True)

    @torch.no_grad()
    def predict(self, images, history, goal, num_samples=1, seed=None):
        """images: 5 PIL images, oldest first. history: (5, 2) positions they were taken from, the last one is (0, 0).
        goal: (2,). Returns (num_samples, 5, 2) waypoints and the time it took in seconds.

        The path comes from a flow matching head that starts from random noise, so more samples only repeat that small
        head and not the whole vision-language model.
        """
        start = time.perf_counter()
        images = [im.convert("RGB").resize(IMAGE_SIZE, Image.BICUBIC) for im in images]
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": PROMPT}]
        text = self.m.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                    add_generation_prompt=True) + "<|im_end|>"
        inputs = self.m.processor(text=text, images=images, padding=True, return_tensors="pt").to(self.m.device)
        positions = np.concatenate([history, np.reshape(goal, (1, 2))]).astype(np.float32)
        inputs["input_waypoints"] = torch.from_numpy(positions).to(self.m.device)[None]
        if seed is not None:
            torch.manual_seed(seed)
        out = self.m.model(**inputs, train=False, train_branch="fm", num_samples=num_samples,
                           special_token2id=self.m.special_token2id)
        paths = out[0].float().cpu().numpy().reshape(num_samples, -1, 2)[:, :5]
        return paths, time.perf_counter() - start
