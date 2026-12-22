"""Short-term memory for the client: past camera frames, and how fast people are moving."""

from collections import deque, namedtuple

import numpy as np

Frame = namedtuple("Frame", "t image x y yaw")


class FrameHistory:
    """Past camera frames with the robot's pose at the time. SocialNav gets 5 of them, `dt` seconds apart."""

    def __init__(self, n=5, dt=1.0, min_gap=0.2):
        self.n, self.dt, self.min_gap = n, dt, min_gap
        self.frames = deque()

    def wants(self, t):
        return not self.frames or t - self.frames[-1].t > self.min_gap - 1e-6

    def add(self, frame):
        self.frames.append(frame)
        while frame.t - self.frames[0].t > (self.n + 1) * self.dt:
            self.frames.popleft()

    def select(self):
        """The n frames, oldest first. At the start, when there aren't enough yet, the oldest one is repeated."""
        if not self.frames:
            return []
        now = self.frames[-1].t
        return [min(self.frames, key=lambda f: abs(f.t - (now - k * self.dt))) for k in range(self.n - 1, -1, -1)]


class PeopleTracker:
    """Positions and smoothed velocities of the people. The simulator always sends them in the same order."""

    def __init__(self):
        self.t = 0.0
        self.pos = self.vel = np.zeros((0, 2))

    def update(self, t, pos):
        pos = np.asarray(pos, dtype=float).reshape(-1, 2)
        if len(pos) != len(self.pos):
            self.vel = np.zeros_like(pos)
        elif t > self.t:
            self.vel = 0.5 * self.vel + 0.5 * (pos - self.pos) / (t - self.t)
        self.t, self.pos = t, pos

    def at(self, t):
        return self.pos + (t - self.t) * self.vel, self.vel.copy()
