"""Embedding progress for the status display: rate over the last five minutes, ETA, and where work runs."""
import math
import threading
import time
from collections import deque

WINDOW_SECONDS = 300
MODES = ("cpu", "waking", "subpc", "subpc_cpu")


class EmbedStats:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.records = deque()  # (time, count)
        self.started = clock()
        self.mode, self.last_error = "cpu", None
        self.batch = 0  # the largest queue since it was last empty: what "progress" is measured against

    def record(self, n: int) -> None:
        with self.lock:
            self.records.append((self.clock(), n))

    def set_mode(self, mode: str, error: str | None = None) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        with self.lock:
            self.mode = mode
            if error is not None or mode != "cpu":
                self.last_error = error

    def snapshot(self, pending: int) -> dict:
        with self.lock:
            now = self.clock()
            while self.records and now - self.records[0][0] > WINDOW_SECONDS:
                self.records.popleft()
            total = sum(n for _, n in self.records)
            span = min(WINDOW_SECONDS, max(now - self.started, 1))
            per_minute = round(total * 60 / span, 1) if total else None
            self.batch = max(self.batch, pending) if pending else 0
            done_ratio = round(1 - pending / self.batch, 3) if self.batch else 1.0
            return {"mode": self.mode, "pending": pending, "per_minute": per_minute,
                    "batch": self.batch, "done_ratio": done_ratio,
                    "eta_minutes": math.ceil(pending / per_minute) if per_minute else None,
                    "last_error": self.last_error}
