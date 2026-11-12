"""Thin in-memory wrapper around SocialNav's own benchmark model loader.

We reuse `SocialNavModel` from third_party/SocialNav/utils/citywalker.py verbatim
(same monkey patches, same model kwargs, same special-token resolution) and only
replace `infer_one` so it takes PIL images + arrays instead of a jsonl record.

All coordinates here are in the *model frame*, in *step units*:
    +Y = forward, +X = right, current position = origin,
    metric = step_units * step_scale.
See docs/SOCIALNAV_IO.md.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

DEFAULT_PROMPT = (
    "You are a quadruped robot dog navigating in a real-world urban environment. "
    "The positive Y direction corresponds to forward, and the positive X direction corresponds to right. "
    "The history and current positions are <input_pos1>, <input_pos2>, <input_pos3>, <input_pos4>, <input_pos5>, "
    "and the goal position is <input_target>, together with the corresponding observation images in the same order. "
    "Predict the next 5 waypoints toward the goal while following social norms."
)


def _import_socialnav(repo: str):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from utils.citywalker import SocialNavModel  # noqa: E402  (repo-relative import)

    return SocialNavModel


@dataclass
class Prediction:
    waypoints: np.ndarray  # (5, 2) model frame, step units
    latency_s: float
    num_tokens: int


class SocialNavPredictor:
    def __init__(self, model_path: str, repo: str, device: str = "cuda:0", flow_steps: int = 5,
                 prompt: str = DEFAULT_PROMPT, image_size: tuple[int, int] | None = (448, 336)):
        SocialNavModel = _import_socialnav(repo)
        self.m = SocialNavModel(model_path, device=device, flow_steps=flow_steps)
        self.device = self.m.device
        self.prompt = prompt
        self.image_size = image_size  # (W, H) resize before the processor; None = as given
        self.num_history = 5

    @torch.no_grad()
    def predict(self, images: list[Image.Image], history: np.ndarray, goal: np.ndarray,
                seed: int | None = None) -> Prediction:
        """images: oldest->newest (len == 5); history: (5,2) incl. current (0,0) last; goal: (2,)."""
        history = np.asarray(history, dtype=np.float32).reshape(-1, 2)
        goal = np.asarray(goal, dtype=np.float32).reshape(2)
        if history.shape[0] != self.num_history:
            raise ValueError(f"history must have {self.num_history} points, got {history.shape[0]}")
        if not images:
            raise ValueError("need at least one image")
        imgs = [im.convert("RGB") for im in images]
        if self.image_size is not None:
            imgs = [im.resize(self.image_size, Image.BICUBIC) for im in imgs]

        t0 = time.perf_counter()
        content = [{"type": "image", "image": im} for im in imgs]
        content.append({"type": "text", "text": self.prompt})
        messages = [{"role": "user", "content": content}]
        proc = self.m.processor
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "<|im_end|>"
        inputs = proc(text=text, images=imgs, padding=True, return_tensors="pt").to(self.device)
        input_wp = np.concatenate([history, goal[None]], axis=0)  # (6,2)
        inputs["input_waypoints"] = torch.tensor(input_wp, dtype=torch.float32, device=self.device).unsqueeze(0)

        if seed is not None:
            torch.manual_seed(seed)
        out = self.m.model(**inputs, train=False, train_branch="fm", num_samples=1,
                           special_token2id=self.m.special_token2id)
        wp = out[0].squeeze(0).detach().float().cpu().numpy()[: self.m.action_chunk]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return Prediction(waypoints=wp, latency_s=time.perf_counter() - t0,
                          num_tokens=int(inputs["input_ids"].shape[1]))


def default_paths():
    work = os.environ.get("WORK", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ckpt = os.environ.get("SOCIALNAV_CKPT", "SocialNav-Qwen2.5-VL-SAFE-GRPO")
    return os.path.join(work, "checkpoints", ckpt), os.path.join(work, "third_party", "SocialNav")
