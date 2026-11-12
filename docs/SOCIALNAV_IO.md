# SocialNav I/O — what the code actually does

Pinned: AMAP-EAI/SocialNav `b958f0683521a024d14d183593750bddac7f75b5`, checkpoint
`zjugyn/SocialNav-Qwen2.5-VL-SAFE-GRPO` (ModelScope; the HF repos were empty when checked).
Resolved by reading `utils/citywalker.py`, `transformers/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py`,
`src/train/monkey_patch_forward.py`, `src/dataset/sft_dataset.py`, and by instrumenting a live forward pass
(`vlm_server/debug_injection.py`).

## Inputs

| Item | Value | Source |
|---|---|---|
| Images | a list of RGB frames, one `{"type":"image"}` content item each, followed by the text prompt; the benchmark uses **5** (history order, oldest first) | `utils/citywalker.py::infer_one` |
| Image size | any; Qwen2.5-VL processor (`min_pixels=3136`, dynamic resolution, 14 px patches, 2×2 merge). We resize to **448×336** → 1077 tokens total for 5 frames | `preprocessor_config.json`, our choice for latency |
| Prompt | **not shipped.** Must contain `<input_pos1>…<input_pos5>` and `<input_target>` (single special tokens, ids 151665–151670 for Qwen2.5-VL, contiguous). We use the prompt from `vlm_server/socialnav_infer.py::DEFAULT_PROMPT` (paper conventions: +Y forward, +X right). Overridable with `--prompt-file`. | tokenizer, paper |
| Chat template | `processor.apply_chat_template(..., add_generation_prompt=True) + "<|im_end|>"` | `infer_one` |
| `input_waypoints` | `(6, 2)` float32: 5 history positions (last = current = `(0,0)`) + goal; each replaces the embedding of its placeholder token via a 2→512→2048 MLP (`input_wp_encoder`) | `_encode_input_waypoints` |
| Frame | ego frame of the newest observation: **+X right, +Y forward** | CityWalker data transform + prompt |
| Units | **step units** = metres / `step_scale` | `citywalker.py` multiplies outputs and GT by `step_scale` |

## Outputs

* 5 waypoints `(5, 2)`, same frame/units, cumulative: the action expert predicts per-step **deltas** in
  `[-1, 1]`, de-normalised to `[-1.25, 1.25]` step units, then `cumsum`'d (`recover_waypoints_from_pred`).
  So consecutive waypoints are at most ~1.25 step units apart → `step_scale` ≈ metres per waypoint step.
* Flow matching: `K=5` Euler steps from Gaussian noise (`num_flow_steps`), noise is random per call
  (we expose `seed` for determinism).
* No arrival head in the released checkpoints (the arrive output is a zero placeholder).

## Choices for the sim (no ground truth exists for these)

| Parameter | Value | Why |
|---|---|---|
| history spacing | **1.0 s sim time** (`history_dt`) | CityWalker-style data is ~1 Hz; the paper/README give no spacing |
| `step_scale` | **0.5 m** | ≈ walking speed (0.45–0.5 m/s, the slowest the Go2 policy tracks) × 1 s; CityWalker teleop test split has 0.42 m |
| goal clip | 20 step units (10 m) | CityWalker goals are ≲ 15 units |
| stationary start | history positions all `(0,0)` with repeated frames | matches SFT augmentation (`sft_dataset.py` replaces history with N(0, 0.02) noise) |

## Measured behaviour (important)

* **Latency**: 375 ms model / 435 ms round trip on an A5000 (bf16, SDPA) → ~2.3 Hz, below the paper's >5 Hz on A10
  (that number likely uses fewer/smaller images or flash-attn; not tried, flash-attn would need a source build).
* **CityWalker sanity check**: on 40 teleop test samples, mean per-sample max angle 20.6° with our wrapper
  (an earlier full-split run with the same checkpoint gave 15.8°); the wrapper is behaving.
* **Weak goal conditioning** (`vlm_server/probe_goal.py`, `debug_injection.py`, fixed flow noise):
  sweeping the goal through −90°…+90° (5 and 15 step units, real or zero history) changes the predicted end
  heading by ≲ 1–2°, for both the Qwen2.5-VL and Qwen2-VL SAFE-GRPO checkpoints. The goal *does* reach the
  model (placeholder tokens present, embeddings replaced, pooled action feature changes by 2–10 %), but the
  waypoints are dominated by the images. `input_wp_encoder.layer1.weight` has norm 0.62 (default init ≈ 13),
  i.e. training shrank it. With the unpublished training prompt the behaviour might differ; with ours, the model
  acts as an image-driven local planner (follow the free space ahead / social cues), not a point-goal planner.
* Consequence for the demo: `waypoint_follower` has `align_mode`:
  * `align` (default): if the goal bearing exceeds 35° the robot rotates toward the goal (exit at 15°), then
    SocialNav's waypoints steer. This is a transparent, logged heuristic, not part of SocialNav.
  * `pure`: SocialNav waypoints only (honest baseline; expected to miss goals that aren't ahead).
