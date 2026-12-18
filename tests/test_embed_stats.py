from app.embed_stats import EmbedStats


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_rate_and_eta_from_last_five_minutes():
    clock = Clock()
    stats = EmbedStats(clock=clock)
    stats.record(16)
    clock.now = 60
    stats.record(16)
    clock.now = 120
    snap = stats.snapshot(160)
    assert snap["per_minute"] == 16.0
    assert snap["eta_minutes"] == 10
    assert snap["pending"] == 160


def test_old_records_drop_out():
    clock = Clock()
    stats = EmbedStats(clock=clock)
    stats.record(16)
    clock.now = 400
    snap = stats.snapshot(10)
    assert snap["per_minute"] is None and snap["eta_minutes"] is None


def test_mode_and_error():
    stats = EmbedStats()
    assert stats.snapshot(0)["mode"] == "cpu"
    stats.set_mode("subpc")
    assert stats.snapshot(0)["mode"] == "subpc" and stats.snapshot(0)["last_error"] is None
    stats.set_mode("cpu", "応答なし")
    assert stats.snapshot(0)["last_error"] == "応答なし"


def test_batch_size_is_the_peak_since_the_queue_was_last_empty():
    stats = EmbedStats(clock=Clock())
    assert stats.snapshot(0)["batch"] == 0
    stats.snapshot(400)
    stats.snapshot(1000)  # more came in while working
    snap = stats.snapshot(250)
    assert snap["batch"] == 1000 and snap["done_ratio"] == 0.75
    assert stats.snapshot(0)["batch"] == 0  # the queue emptied: the next batch starts afresh
    assert stats.snapshot(30)["batch"] == 30
