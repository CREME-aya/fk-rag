"""Runs against the live compose stack: RAG_E2E_URL and RAG_E2E_TOKEN must be set."""
import os
import time

import httpx
import pytest

pytestmark = pytest.mark.slow
URL, TOKEN = os.getenv("RAG_E2E_URL", "http://127.0.0.1:8096"), os.getenv("RAG_E2E_TOKEN", "")
H = {"Authorization": f"Bearer {TOKEN}", "X-RAG-Model": "e2e"}
DOCS = [
    ("subPCの自動スリープ", "サブPCはゲームが動いていないと15分後に自動でスリープする。Windows Updateの処理中は延期する。"),
    ("restic backup", "We back up the repository to Google Drive with restic over rclone, encrypted, keeping daily snapshots."),
    ("Minecraftの停止予告", "参加者がいると20秒前・10秒前・5秒前にゲーム内でsayを送ってから停止する。uses rcon-cli."),
]


def test_e2e_create_search_semantic():
    ids = []
    for title, body in DOCS:
        response = httpx.post(f"{URL}/v1/entries", headers=H, json={"type": "document", "title": f"e2e {title}", "body": body})
        assert response.status_code in (200, 201)
        ids.append(response.json()["id"] or response.json()["duplicate_of"])
    deadline = time.time() + 300
    while httpx.get(f"{URL}/v1/status", headers=H).json()["pending"] and time.time() < deadline:
        time.sleep(3)
    result = httpx.get(f"{URL}/v1/search", headers=H, params={"q": "暗号化したバックアップの保存先"}).json()
    assert result["semantic"] is True
    assert ids[1] in [h["id"] for h in result["hits"][:3]]  # English doc found from a Japanese question
