from app.embed_stats import EmbedStats
from app.embedder import Worker
from app.offload import OffloadError, Offloader

MODEL = "intfloat/multilingual-e5-base"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeClient:
    def __init__(self, device="cpu"):
        self.calls, self.device, self.relays, self.fail_embed, self.model = [], device, 0, False, MODEL

    def status(self):
        self.calls.append("status")
        return {"state": "online", "relays": self.relays, "embed": "running"}

    def wake(self):
        self.calls.append("wake")

    def start(self):
        self.calls.append("start")
        return {"embed": "running", "device": self.device, "model": self.model}

    def embed(self, texts):
        self.calls.append("embed")
        if self.fail_embed:
            raise OffloadError("subPC が応答しません")
        return {"vectors": [[0.5] * 768 for _ in texts], "model": self.model, "device": self.device}

    def stop(self):
        self.calls.append("stop")


class FakeIndex:
    def __init__(self, n):
        self.rows = {i: f"text {i}" for i in range(n)}
        self.stored = {}

    def pending(self, limit, *, newest=False):
        return sorted(self.rows.items(), reverse=newest)[:limit]

    def pending_count(self):
        return len(self.rows)

    def store_vectors(self, rows):
        for chunk_id, vector in rows:
            self.stored[chunk_id] = vector
            self.rows.pop(chunk_id, None)


class LocalEmbedder:
    def __init__(self):
        self.calls = 0

    def passages(self, texts):
        self.calls += 1
        return [[0.1] * 768 for _ in texts]


def make(n, client=None, clock=None):
    clock = clock or Clock()
    client = client or FakeClient()
    stats = EmbedStats(clock=clock)
    offloader = Offloader(client, stats, model=MODEL, clock=clock)
    local = LocalEmbedder()
    worker = Worker(FakeIndex(n), local, stats=stats, offloader=offloader)
    return worker, offloader, client, stats, local, clock


def test_starts_at_threshold_not_below():
    worker, offloader, client, stats, local, _ = make(999)
    worker.run_once()
    assert not offloader.active and "start" not in client.calls and local.calls == 1
    worker, offloader, client, stats, local, _ = make(1000)
    worker.run_once()
    assert client.calls[:2] == ["wake", "start"] and offloader.active
    assert stats.snapshot(0)["mode"] == "subpc_cpu" and local.calls == 0


def test_gpu_device_shows_subpc():
    worker, offloader, client, stats, _, _ = make(1000, FakeClient(device="cuda"))
    worker.run_once()
    assert stats.snapshot(0)["mode"] == "subpc"


def test_keeps_offloading_until_zero():
    worker, offloader, client, stats, local, _ = make(1000)
    worker.run_once()
    worker.index.rows = {i: "t" for i in range(500)}
    worker.run_once()
    assert offloader.active and "stop" not in client.calls
    worker.index.rows = {}
    worker.run_once()
    assert not offloader.active and client.calls[-1] == "stop" and stats.snapshot(0)["mode"] == "cpu"


def test_remote_failure_falls_back_and_keeps_pending():
    worker, offloader, client, stats, local, clock = make(2000)
    client.fail_embed = True
    assert worker.run_once() == 16
    assert local.calls == 1 and len(worker.index.stored) == 16  # the batch was done on the notePC CPU
    assert not offloader.active and stats.snapshot(0)["last_error"]
    client.fail_embed = False
    starts = client.calls.count("start")
    clock.now = 599
    worker.run_once()
    assert client.calls.count("start") == starts
    clock.now = 600
    worker.run_once()
    assert client.calls.count("start") == starts + 1 and offloader.active


def test_wrong_model_from_remote_is_not_stored():
    worker, offloader, client, stats, local, _ = make(1000)
    client.model = "other-model"
    worker.run_once()
    assert all(v == [0.1] * 768 for v in worker.index.stored.values())  # only notePC vectors stored
    assert not offloader.active


def test_wrong_dimension_from_remote_is_not_stored():
    worker, offloader, client, stats, local, _ = make(1000)
    client.embed = lambda texts: {"vectors": [[0.5] * 3 for _ in texts], "model": MODEL, "device": "cpu"}
    worker.run_once()
    assert all(len(v) == 768 for v in worker.index.stored.values()) and not offloader.active


def test_game_stops_offload():
    worker, offloader, client, stats, local, clock = make(5000)
    worker.run_once()
    client.relays = 1
    clock.now = 61
    worker.run_once()
    assert not offloader.active and "stop" in client.calls
    assert "ゲーム" in stats.snapshot(0)["last_error"]


def test_start_failure_falls_back():
    client = FakeClient()
    def broken():
        raise OffloadError("起動できません")
    client.start = broken
    worker, offloader, client, stats, local, _ = make(1000, client)
    worker.run_once()
    assert not offloader.active and local.calls == 1 and stats.snapshot(0)["mode"] == "cpu"


def test_no_socket_means_cpu_only():
    stats = EmbedStats()
    local = LocalEmbedder()
    worker = Worker(FakeIndex(5000), local, stats=stats, offloader=None)
    worker.run_once()
    assert local.calls == 1 and stats.snapshot(0)["mode"] == "cpu"


def test_missing_socket_skips_offload_quietly():
    clock = Clock()
    client = FakeClient()
    stats = EmbedStats(clock=clock)
    offloader = Offloader(client, stats, model=MODEL, clock=clock, available=lambda: False)
    worker = Worker(FakeIndex(5000), LocalEmbedder(), stats=stats, offloader=offloader)
    worker.run_once()
    assert client.calls == [] and stats.snapshot(0)["last_error"] is None


def test_reserved_game_blocks_wake():
    client = FakeClient()
    worker = Offloader(client, EmbedStats(), model=MODEL, threshold=1)
    worker.reservation = lambda action: "busy"
    worker.tick(10)
    assert client.calls == [] and not worker.active


def test_yield_only_releases_after_stop():
    client = FakeClient()
    worker = Offloader(client, EmbedStats(), model=MODEL, threshold=1)
    def reserve(action):
        client.calls.append(action)
        return "yield" if action == "check" else "ok"
    worker.reservation = reserve
    worker.tick(10)
    worker.tick(9)
    assert client.calls == ["claim", "wake", "start", "check", "stop", "release"]
    assert not worker.active


def test_failed_stop_keeps_reservation():
    client = FakeClient()
    worker = Offloader(client, EmbedStats(), model=MODEL, threshold=1)
    def failed_stop():
        raise OffloadError("offline")
    client.stop = failed_stop
    worker.reservation = lambda action: client.calls.append(action) or "yield"
    worker.active = True
    worker.tick(9)
    assert "release" not in client.calls and worker.recover


def test_power_local_does_not_claim_or_wake():
    worker, offloader, client, stats, local, _ = make(1000)
    offloader.power = lambda: {"action": "local"}
    offloader.reservation = lambda command: client.calls.append(command) or "ok"
    worker.run_once()
    assert not client.calls and local.calls == 1
    assert stats.snapshot(0)["mode"] == "cpu"


def test_power_reuse_never_sends_wol():
    worker, offloader, client, _, _, _ = make(1000)
    offloader.power = lambda: {"action": "reuse"}
    worker.run_once()
    assert client.calls[:2] == ["status", "start"]
    assert "wake" not in client.calls


def test_sleep_race_after_claim_releases_without_waking():
    worker, offloader, client, _, local, _ = make(1000)
    offloader.power = lambda: {"action": "reuse"}
    offloader.reservation = lambda command: client.calls.append(command) or "ok"
    client.status = lambda: {"state":"sleeping"}
    worker.run_once()
    assert client.calls == ["claim","release"]
    assert local.calls == 1


def test_note_pc_assists_while_subpc_works():
    worker, offloader, client, stats, local, _ = make(1000)
    assert worker.assist_once() == 0 and local.calls == 0  # not offloading: the main loop has this CPU
    remote = client.embed

    def embed(texts):  # the notePC takes a batch while the subPC is busy with another
        assert worker.assist_once() == 8
        return remote(texts)
    client.embed = embed
    assert worker.run_once() == 16
    stored = worker.index.stored
    assert {i for i, v in stored.items() if v[0] == 0.5} == set(range(16))
    assert {i for i, v in stored.items() if v[0] == 0.1} == set(range(992, 1000))
    snap = stats.snapshot(976)
    assert sorted(snap["places"]) == ["cpu", "subpc_cpu"] and snap["done_by"] == {"cpu": 8, "subpc_cpu": 16}
    assert not worker.claimed


def test_note_pc_keeps_working_while_subpc_wakes():
    worker, offloader, client, stats, local, _ = make(1000)
    done = []
    client.wake = lambda: done.append(worker.assist_once())
    worker.run_once()
    assert done == [8] and offloader.active and not offloader.starting


def test_the_same_chunk_is_never_taken_twice():
    worker, offloader, client, stats, local, _ = make(1000)
    worker.run_once()
    worker.index.rows = {i: "t" for i in range(20)}
    with worker._claim(16) as front, worker._claim(8, newest=True) as back:
        assert len(front) == 16 and [i for i, _ in back] == [19, 18, 17, 16]
        with worker._claim(16) as none:
            assert none == []
    assert not worker.claimed


def test_claims_are_released_after_a_failure():
    worker, offloader, client, stats, local, _ = make(1000)
    worker.run_once()
    local.passages = lambda texts: 1 / 0
    try:
        worker.assist_once()
    except ZeroDivisionError:
        pass
    assert not worker.claimed and len(worker.index.rows) == 984


def test_both_loops_drain_a_real_index_together(tmp_path):
    import threading
    import time

    from app.index import Index
    worker, offloader, client, stats, local, _ = make(0)
    index = worker.index = Index(tmp_path / "i.sqlite", dim=768)
    index.db.execute("INSERT INTO entries(id, title) VALUES ('e', 't')")
    index.db.executemany("INSERT INTO chunks(entry_id,seq,text,embedding_pending) VALUES ('e',?,?,1)",
                         [(i, f"text {i}") for i in range(1200)])
    index.db.commit()
    seen, remote, near = [], client.embed, local.passages
    client.embed = lambda texts: (time.sleep(0.002), seen.extend(texts), remote(texts))[2]
    local.passages = lambda texts: (time.sleep(0.002), seen.extend(texts), near(texts))[2]
    worker.idle_sleep = 0.01
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,))
    thread.start()
    deadline = time.monotonic() + 30
    while (index.pending_count() or offloader.active) and time.monotonic() < deadline:
        time.sleep(0.02)
    stop.set()
    thread.join(5)
    assert index.pending_count() == 0 and not offloader.active and client.calls[-1] == "stop"
    assert len(seen) == len(set(seen)) == 1200  # everything once
    assert index.db.execute("SELECT count(*) FROM vec_chunks").fetchone()[0] == 1200
    assert 0 < local.calls < 150  # both took part
