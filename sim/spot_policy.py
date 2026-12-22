"""Spot's walking policy: Isaac Lab's pretrained checkpoint (reinforcement learning, PPO), made left/right symmetric.

The policy that ships with Isaac Sim limps, because nothing in its training asks for a symmetric gait. Averaging
a policy with its own mirror image removes the limp without retraining:

    a(o) = (pi(o) + M pi(M o)) / 2        where M swaps left and right

The network takes a 48-D observation (base linear and angular velocity, gravity direction, velocity command, joint
positions, joint velocities, last action) and outputs 12 joint position offsets. Joints are ordered hip roll, hip
pitch, knee, each for the front left, front right, hind left and hind right leg.
"""

import hashlib
import os
import urllib.request

import numpy as np

# Only this release still walks after being averaged, so the file is checked against its hash.
CHECKPOINT_URL = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/"
                  "PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Spot-v0/checkpoint.pt")
CHECKPOINT_SHA256 = "e67e042130fabb242c05e0e70cdf9b8ae446b9f5fad4f1d264dab925618a8e44"

SWAP_LEGS = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
JOINT_SIGN = np.array([-1] * 4 + [1] * 8, dtype=np.float32)                     # only hip roll changes sign
BASE_SIGN = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1], dtype=np.float32)


def mirror_action(a):
    return a[SWAP_LEGS] * JOINT_SIGN


def mirror_obs(o):
    """What the robot would observe in the mirrored world."""
    return np.concatenate([o[:12] * BASE_SIGN, mirror_action(o[12:24]), mirror_action(o[24:36]),
                           mirror_action(o[36:48])])


class SymmetricPolicy:
    """Takes the place of the model inside Isaac Sim's RobotPolicyRunner."""

    def __init__(self, network):
        self.network = network

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        return 0.5 * (self.network(obs) + mirror_action(self.network(mirror_obs(obs))))

    def reset(self):
        pass

    def close(self):
        pass


def load_spot_policy(path):
    """Load the checkpoint, downloading it to `path` the first time."""
    import torch

    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(CHECKPOINT_URL, path + ".part")
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != CHECKPOINT_SHA256:
            raise RuntimeError(f"{path} is not the expected checkpoint, delete it to download it again")

    weights = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    net = torch.nn.Sequential(torch.nn.Linear(48, 512), torch.nn.ELU(), torch.nn.Linear(512, 256), torch.nn.ELU(),
                              torch.nn.Linear(256, 128), torch.nn.ELU(), torch.nn.Linear(128, 12))
    net.load_state_dict({k.removeprefix("mlp."): v for k, v in weights.items() if k.startswith("mlp.")})

    def run(obs):
        with torch.no_grad():
            return net(torch.from_numpy(obs)[None])[0].numpy().copy()

    return SymmetricPolicy(run)
