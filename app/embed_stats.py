"""Embedding progress for the status display: rate over the last five minutes, ETA, and where work runs."""
import math
import threading
import time
from collections import deque

WINDOW_SECONDS = 300
PLACE_SECONDS = 60  # a place that finished work this recently counts as "in use"
MODES = ("cpu", "waking", "subpc", "subpc_cpu")


class EmbedStats:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.records = deque()  # (time, count, place)
        self.started = None  # when the current run began; None while the queue is empty
        self.done = {}  # place -> chunks finished in the current run
        self.mode, self.last_error = "cpu", None

    def begin(self) -> None:
        """Work is about to be done: a run starts here unless one is already going."""
        with self.lock:
            if self.started is None:
                self.started = self.clock()

    def finish(self) -> None:
        """The queue is empty: the next run is measured afresh."""
        with self.lock:
            self._reset()

    def _reset(self) -> None:
        self.started = None
        self.records.clear()
        self.done = {}

    def record(self, n: int, place: str = "cpu") -> None:
        with self.lock:
            now = self.clock()
            if self.started is None:
                self.started = now
            self.records.append((now, n, place))
            self.done[place] = self.done.get(place, 0) + n

    def set_mode(self, mode: str, error: str | None = None) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        with self.lock:
            self.mode = mode
            if error is not None or mode != "cpu":
                self.last_error = error

    def snapshot(self, pending: int) -> dict:
        with self.lock:
            if not pending:
                self._reset()
            now = self.clock()
            while self.records and now - self.records[0][0] > WINDOW_SECONDS:
                self.records.popleft()
            total = sum(n for _, n, _ in self.records)
            span = min(WINDOW_SECONDS, max(now - self.started, 1)) if self.started is not None else 1
            per_minute = round(total * 60 / span, 1) if total else None
            # Entries may keep arriving, so progress is what this run finished against that plus what is left.
            done = sum(self.done.values())
            batch = done + pending
            done_ratio = round(done / batch, 3) if batch else 1.0
            places = [p for p in self.done if any(q == p and now - t <= PLACE_SECONDS for t, _, q in self.records)]
            return {"mode": self.mode, "pending": pending, "per_minute": per_minute,
                    "batch": batch, "done_ratio": done_ratio, "places": places, "done_by": dict(self.done),
                    "eta_minutes": math.ceil(pending / per_minute) if per_minute else None,
                    "last_error": self.last_error}
