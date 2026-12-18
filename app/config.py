"""Settings for every RAG service, read from RAG_* environment variables."""
import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    repo_dir: Path
    assets_dir: Path
    index_db: Path
    ops_db: Path
    clients_file: Path
    embed_model: str
    embed_dim: int
    embedder_url: str
    api_url: str
    internal_token: str
    warn_bytes: int
    image_limit_bytes: int
    commit_interval_seconds: int = 300
    commit_batch: int = 50
    max_image_bytes: int = 20 * 1024 * 1024
    max_body_bytes: int = 1024 * 1024
    external_writes_per_hour: int = 60
    embed_threads: int = 2
    offload_threshold: int = 1000
    offload_socket: str = "/run/subpc-rag/rag.sock"


def load_settings() -> Settings:
    data = Path(os.getenv("RAG_DATA_DIR", "/data"))
    return Settings(
        data_dir=data,
        repo_dir=data / "repo",
        assets_dir=data / "assets",
        index_db=data / "db" / "index.sqlite",
        ops_db=data / "db" / "ops.sqlite",
        clients_file=Path(os.getenv("RAG_CLIENTS_FILE", "/app/clients.yaml")),
        embed_model=os.getenv("RAG_EMBED_MODEL", "intfloat/multilingual-e5-base"),
        embed_dim=int(os.getenv("RAG_EMBED_DIM", "768")),
        embedder_url=os.getenv("RAG_EMBEDDER_URL", "http://embedder:8097"),
        api_url=os.getenv("RAG_API_URL", "http://api:8096"),
        internal_token=os.getenv("RAG_INTERNAL_TOKEN", ""),
        warn_bytes=int(os.getenv("RAG_WARN_BYTES", str(120 * 10**9))),
        image_limit_bytes=int(os.getenv("RAG_IMAGE_LIMIT_BYTES", str(145 * 10**9))),
        embed_threads=int(os.getenv("RAG_EMBED_THREADS", "2")),
        offload_threshold=int(os.getenv("RAG_OFFLOAD_THRESHOLD", "1000")),
        offload_socket=os.getenv("RAG_OFFLOAD_SOCKET", "/run/subpc-rag/rag.sock"),
    )


@dataclass(frozen=True)
class Client:
    name: str
    token_sha256: str
    external: bool
    allowed_ips: tuple[str, ...] = ()


def load_clients(path) -> dict[str, Client]:
    """Map token sha256 -> Client. The file never holds plain tokens."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    clients = {}
    for item in raw.get("clients", []):
        digest = str(item["token_sha256"]).lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"token_sha256 of {item.get('name')} is not a sha256 hex digest")
        clients[digest] = Client(
            name=str(item["name"]), token_sha256=digest, external=bool(item.get("external", False)),
            allowed_ips=tuple(str(ip) for ip in item.get("allowed_ips", []) or ()),
        )
    return clients
