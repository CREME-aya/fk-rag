import dataclasses

import pytest

from app.config import load_settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path / "data"))
    return dataclasses.replace(load_settings(), clients_file=tmp_path / "clients.yaml")
