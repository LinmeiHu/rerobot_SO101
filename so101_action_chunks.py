"""Schedule overlapping action chunks without blocking the SO-101 control loop."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

import numpy as np


@dataclass(frozen=True)
class Chunk:
    frame: int
    observed_at: float
    actions: np.ndarray

    def action_at(self, frame):
        offset = frame - self.frame
        if 0 <= offset < len(self.actions):
            return self.actions[offset]
        return None


class AsyncActionChunks:
    def __init__(self, predict, initial, submit_every=3, blend_frames=3, max_age=.28):
        self.predict = predict
        self.active = initial
        self.old = None
        self.switch_frame = 0
        self.submit_every = submit_every
        self.blend_frames = blend_frames
        self.max_age = max_age
        self.next_submit = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="so101-policy")
        self.pending = None

    def close(self, wait=False):
        self.executor.shutdown(wait=wait, cancel_futures=True)

    def _infer(self, frame, observed_at, previous, observation):
        result = self.predict(previous, observation)
        return Chunk(frame, observed_at, result), monotonic() - observed_at

    def step(self, frame, observed_at, previous, observation):
        finished = None
        if self.pending is not None and self.pending.done():
            chunk, duration = self.pending.result()
            self.pending = None
            if (chunk.actions.ndim != 2 or chunk.actions.shape[1] != 6
                    or not np.isfinite(chunk.actions).all()):
                raise RuntimeError("策略返回了无效的动作块")
            if observed_at - chunk.observed_at <= self.max_age and chunk.action_at(frame) is not None:
                self.old = self.active
                self.active = chunk
                self.switch_frame = frame
                finished = round(duration * 1000, 2)
        if self.pending is None and frame >= self.next_submit:
            self.pending = self.executor.submit(self._infer, frame, observed_at, previous, observation)
            self.next_submit = frame + self.submit_every
        action = self.active.action_at(frame)
        if observed_at - self.active.observed_at > self.max_age or action is None:
            raise RuntimeError("动作块已过期，控制停止")
        alpha = min(1.0, (frame - self.switch_frame + 1) / self.blend_frames) if self.old else 1.0
        if alpha < 1.0:
            previous_action = self.old.action_at(frame)
            if previous_action is not None:
                action = (1 - alpha) * previous_action + alpha * action
        else:
            self.old = None
        return action, {"chunk_frame": self.active.frame, "inference_ms": finished}
