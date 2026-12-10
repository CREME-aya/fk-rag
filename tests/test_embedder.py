import numpy as np
import pytest

from app.embedder import Embedder, Worker, sync_model
from app.index import Index
from app.model import Entry, new_id


class Fake:
    def __init__(self):
        self.seen = []

    def __call__(self, texts):
        self.seen += list(texts)
        return np.array([[3.0, 4.0, 0.0, 0.0] for _ in texts])


def add(index, body):
    index.upsert(Entry(id=new_id(), type="memory", title="t", created="2026-12-10T10:00:00+09:00",
                       updated="2026-12-10T10:00:00+09:00", author="a", body=body))


def test_prefixes_and_normalization():
    fake = Fake()
    embedder = Embedder(fake, model_name="fake")
    vector = embedder.query("質問")
    assert fake.seen == ["query: 質問"] and vector == pytest.approx([0.6, 0.8, 0.0, 0.0])
    embedder.passages(["本文"])
    assert fake.seen[-1] == "passage: 本文"


def test_worker_drains_backlog_after_restart(tmp_path):
    index = Index(tmp_path / "i.sqlite", dim=4)
    for i in range(5):
        add(index, f"本文その{i}")
    assert index.pending_count() == 5
    worker = Worker(Index(tmp_path / "i.sqlite", dim=4), Embedder(Fake(), model_name="fake"), batch=2)
    assert worker.run_once() == 2
    while worker.run_once():
        pass
    assert index.pending_count() == 0


def test_model_change_requeues_all(tmp_path):
    index = Index(tmp_path / "i.sqlite", dim=4)
    add(index, "本文")
    sync_model(index, "model-a")
    Worker(index, Embedder(Fake(), model_name="model-a")).run_once()
    assert index.pending_count() == 0
    sync_model(index, "model-a")
    assert index.pending_count() == 0
    sync_model(index, "model-b")
    assert index.pending_count() == 1


@pytest.mark.slow
def test_real_model_dim_768(tmp_path):
    cache = "/models" if __import__("os").path.isdir("/models") else tmp_path
    embedder = Embedder.load("intfloat/multilingual-e5-base", cache, threads=2)
    assert len(embedder.query("subPC の自動スリープ")) == 768
