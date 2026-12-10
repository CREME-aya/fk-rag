import hashlib
from pathlib import Path

from app.config import load_clients, load_settings


def test_defaults_follow_spec(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    s = load_settings()
    assert s.repo_dir == tmp_path / "repo"
    assert s.assets_dir == tmp_path / "assets"
    assert s.index_db == tmp_path / "db" / "index.sqlite"
    assert s.ops_db == tmp_path / "db" / "ops.sqlite"
    assert s.commit_interval_seconds == 300
    assert s.commit_batch == 50
    assert s.warn_bytes == 120 * 10**9
    assert s.image_limit_bytes == 145 * 10**9
    assert s.max_image_bytes == 20 * 1024 * 1024
    assert s.max_body_bytes == 1024 * 1024
    assert s.external_writes_per_hour == 60
    assert s.embed_model == "intfloat/multilingual-e5-base"
    assert s.embed_dim == 768


def test_clients_file_hashes_tokens(tmp_path):
    token = "secret-token"
    digest = hashlib.sha256(token.encode()).hexdigest()
    path = tmp_path / "clients.yaml"
    path.write_text(
        "clients:\n"
        f"  - name: mainpc-local\n    token_sha256: {digest}\n    external: false\n    allowed_ips: [192.168.137.10]\n"
        "  - name: claude\n    token_sha256: \"" + "0" * 64 + "\"\n    external: true\n"
    )
    clients = load_clients(path)
    assert clients[digest].name == "mainpc-local"
    assert clients[digest].allowed_ips == ("192.168.137.10",)
    assert clients["0" * 64].external is True
    assert token not in clients
