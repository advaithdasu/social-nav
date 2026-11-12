"""Time-spaced observation history for SocialNav (pure Python, unit-tested).

SocialNav consumes n=5 (image, position) pairs. We sample them by *sim time*
spacing `dt` (default 1.0 s), not per camera callback: for a query at time t we
pick, for each k in 4..0, the stored frame closest to t - k*dt. Before enough
history exists, the oldest frame is repeated (the robot was standing still),
which matches SocialNav's own training-time history augmentation (near-zero
history offsets).
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class Frame:
    stamp: float           # sim seconds
    image: Any             # whatever the caller stores (e.g. JPEG bytes)
    x: float               # odom position of base_link at `stamp`
    y: float
    yaw: float


class History:
    def __init__(self, n: int = 5, dt: float = 1.0, keep_s: float | None = None, min_store_dt: float = 0.1):
        self.n = n
        self.dt = dt
        self.keep_s = keep_s if keep_s is not None else dt * (n + 1)
        self.min_store_dt = min_store_dt
        self._frames: deque[Frame] = deque()

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def add(self, frame: Frame) -> bool:
        """Store a frame if it is at least min_store_dt newer than the last one."""
        if self._frames and frame.stamp < self._frames[-1].stamp:
            self.clear()  # time went backwards (sim reset)
        if self._frames and frame.stamp - self._frames[-1].stamp < self.min_store_dt:
            return False
        self._frames.append(frame)
        while self._frames and frame.stamp - self._frames[0].stamp > self.keep_s:
            self._frames.popleft()
        return True

    def latest(self) -> Frame | None:
        return self._frames[-1] if self._frames else None

    def select(self) -> list[Frame]:
        """n frames, oldest first, last one = newest stored frame."""
        if not self._frames:
            return []
        stamps = [f.stamp for f in self._frames]
        t = stamps[-1]
        out = []
        for k in range(self.n - 1, -1, -1):
            target = t - k * self.dt
            i = bisect.bisect_left(stamps, target)
            if i <= 0:
                out.append(self._frames[0])
                continue
            if i >= len(stamps):
                out.append(self._frames[-1])
                continue
            before, after = self._frames[i - 1], self._frames[i]
            out.append(before if target - before.stamp <= after.stamp - target else after)
        return out
