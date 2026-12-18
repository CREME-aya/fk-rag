import numpy as np
from fastapi.testclient import TestClient

from app.embedder import Embedder
from app.remote_embed import create_app


def fake_embedder():
    def encode_raw(texts):
        return np.array([[float(len(t)), 1.0, 2.0] for t in texts], dtype=np.float32)
    return Embedder(encode_raw, model_name="intfloat/multilingual-e5-base")


def test_embed_returns_normalized_vectors_and_model():
    with TestClient(create_app(fake_embedder(), device="cpu")) as http:
        body = http.post("/embed", json={"texts": ["一つ目", "二つ目の文"]}).json()
    assert len(body["vectors"]) == 2
    for v in body["vectors"]:
        assert abs(np.linalg.norm(v) - 1) < 1e-6
    assert body["model"] == "intfloat/multilingual-e5-base" and body["device"] == "cpu"


def test_embed_rejects_more_than_32_texts():
    with TestClient(create_app(fake_embedder(), device="cpu")) as http:
        assert http.post("/embed", json={"texts": ["a"] * 33}).status_code == 422


def test_health_reports_model_and_device():
    with TestClient(create_app(fake_embedder(), device="cuda")) as http:
        assert http.get("/health").json() == {"model_loaded": True, "model": "intfloat/multilingual-e5-base",
                                              "device": "cuda"}


def test_idle_exit_after_limit():
    from app.remote_embed import idle_expired
    assert not idle_expired(last_used=100.0, now=999.0, limit=900)
    assert idle_expired(last_used=100.0, now=1001.0, limit=900)
    assert not idle_expired(last_used=100.0, now=10_000.0, limit=0)  # 0 disables


def test_embed_updates_last_used():
    app = create_app(fake_embedder(), device="cpu")
    before = app.state.embed["last_used"]
    with TestClient(app) as http:
        http.post("/embed", json={"texts": ["a"]})
    assert app.state.embed["last_used"] > before
