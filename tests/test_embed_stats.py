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


def test_progress_counts_finished_work_even_while_more_arrives():
    stats = EmbedStats(clock=Clock())
    assert stats.snapshot(0)["batch"] == 0 and stats.snapshot(0)["done_ratio"] == 1.0
    assert stats.snapshot(800)["done_ratio"] == 0.0
    stats.record(2400)
    snap = stats.snapshot(800)  # the queue was topped up all along
    assert snap["batch"] == 3200 and snap["done_ratio"] == 0.75
    stats.finish()  # the queue emptied: the next run starts afresh
    snap = stats.snapshot(30)
    assert snap["batch"] == 30 and snap["done_ratio"] == 0.0


def test_idle_time_does_not_slow_the_rate():
    clock = Clock()
    stats = EmbedStats(clock=clock)
    clock.now = 1000  # idle since the service started
    stats.begin()
    clock.now = 1060
    stats.record(64)
    assert stats.snapshot(64)["per_minute"] == 64.0


def test_places_in_use_and_their_share():
    clock = Clock()
    stats = EmbedStats(clock=clock)
    stats.record(16)
    clock.now = 30
    stats.record(64, "subpc")
    snap = stats.snapshot(100)
    assert snap["places"] == ["cpu", "subpc"] and snap["done_by"] == {"cpu": 16, "subpc": 64}
    clock.now = 80  # notePC has not worked for over a minute
    snap = stats.snapshot(100)
    assert snap["places"] == ["subpc"] and snap["done_by"] == {"cpu": 16, "subpc": 64}
