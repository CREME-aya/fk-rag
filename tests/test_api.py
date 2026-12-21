import asyncio
import hashlib
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Client
from app.service import build_service

TOKEN, EXT = "local-token", "claude-token"


def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()


def down(query):
    raise ConnectionError("embedder down")


@pytest.fixture
def parts(settings):
    clients = {digest(TOKEN): Client("mainpc-local", digest(TOKEN), False, ("testclient", "127.0.0.1")),
               digest(EXT): Client("claude", digest(EXT), True)}
    service = build_service(settings, embed=down)
    return create_app(settings, clients, service), service


def auth(token=TOKEN, model="qwen"):
    return {"Authorization": f"Bearer {token}", "X-RAG-Model": model}


def test_auth_token_and_ip_allowlist(parts):
    app, _ = parts
    with TestClient(app) as http:
        assert http.get("/health").json() == {"ok": True}
        assert http.get("/v1/status").status_code == 401
        assert http.get("/v1/status", headers=auth("wrong")).status_code == 401
        assert http.get("/v1/status", headers=auth()).status_code == 200
        assert http.get("/v1/status", headers=auth(EXT)).status_code == 200  # no allowlist set


def test_ip_outside_allowlist_is_forbidden(settings):
    clients = {digest(TOKEN): Client("mainpc-local", digest(TOKEN), False, ("10.0.0.9",))}
    with TestClient(create_app(settings, clients, build_service(settings, embed=down))) as http:
        assert http.get("/v1/status", headers=auth()).status_code == 403
        assert http.post("/mcp", headers=auth(), json={}).status_code == 403


def test_error_mapping(parts):
    app, _ = parts
    with TestClient(app) as http:
        created = http.post("/v1/entries", headers=auth(), json={"type": "memory", "title": "競合", "body": "最初"})
        assert created.status_code == 201
        id = created.json()["id"]
        seen = http.get(f"/v1/entries/{id}", headers=auth()).json()["updated"]
        assert http.patch(f"/v1/entries/{id}", headers=auth(), json={"expected_updated": seen, "body": "一"}).status_code == 200
        assert http.patch(f"/v1/entries/{id}", headers=auth(), json={"expected_updated": seen, "body": "二"}).status_code == 409
        assert http.get("/v1/entries/01ARZ3NDEKTSV4RRFFQ69G5FAV", headers=auth()).status_code == 404
        assert http.get("/v1/entries/..%2Fx", headers=auth()).status_code in (400, 404)
        assert http.post("/v1/entries", headers=auth(), json={"type": "bad", "title": "x", "body": "y"}).status_code == 400
        big = {"type": "document", "title": "大", "body": "a" * (1024 * 1024 + 1)}
        assert http.post("/v1/entries", headers=auth(), json=big).status_code == 413


def test_write_succeeds_when_embedder_down(parts):
    app, service = parts
    with TestClient(app) as http:
        assert http.post("/v1/entries", headers=auth(), json={"type": "memory", "title": "埋め込み停止中",
                                                               "body": "全文検索では見つかる内容"}).status_code == 201
        result = http.get("/v1/search", headers=auth(), params={"q": "全文検索では"}).json()
        assert len(result["hits"]) == 1 and result["semantic"] is False
    assert service.index.pending_count() == 1


def test_shutdown_flushes_commits(parts):
    app, service = parts
    with TestClient(app) as http:
        http.post("/v1/entries", headers=auth(), json={"type": "memory", "title": "終了時", "body": "コミットされる"})
    assert "mainpc-local (qwen)" in service.git.git("log", "--format=%an")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_mcp_lists_seven_tools_and_create_roundtrip(parts):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    app, _ = parts
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)

    async def run():
        async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp", headers=auth(model="qwen")) as (r, w, _):
            async with ClientSession(r, w) as session:
                await session.initialize()
                names = sorted(t.name for t in (await session.list_tools()).tools)
                created = await session.call_tool("create", {"type": "memory", "title": "MCPから",
                                                             "body": "MCP経由で書いた記憶"})
                found = await session.call_tool("search", {"query": "MCP経由で書いた"})
                future = await session.call_tool("search", {"query": "MCP経由で書いた", "start": "2999-01-01"})
                assert "MCPから" not in str(future.content)
                by_arg = await session.call_tool("create", {"type": "memory", "title": "引数でモデル名",
                                                            "body": "今のモデルを引数で渡す", "model": "claude-opus-5-5"})
                return names, created, found, by_arg

    try:
        names, created, found, by_arg = asyncio.run(run())
    finally:
        server.should_exit = True
        thread.join(5)
    assert names == ["archive", "create", "get", "list_recent", "search", "status", "update"]
    assert not created.isError and "MCP経由で書いた記憶" not in str(created.content)
    assert "MCPから" in str(found.content)
    # A model given as a tool argument (the model actually in use) wins over the X-RAG-Model header.
    import json
    service = parts[1]
    entries = {e.title: e for e in (service.store.read(json.loads(c.content[0].text)["id"]) for c in (created, by_arg))}
    assert entries["MCPから"].author == "mainpc-local (qwen)"
    assert entries["引数でモデル名"].author == "mainpc-local (claude-opus-5-5)"


def test_asset_served_to_authenticated_clients(parts):
    import base64, re
    app, _ = parts
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
    with TestClient(app) as http:
        created = http.post("/v1/entries", headers=auth(), json={
            "type": "document", "title": "図", "body": "説明",
            "images": [{"data_base64": base64.b64encode(png).decode(), "caption": "構成図"}]}).json()
        body = http.get(f"/v1/entries/{created['id']}", headers=auth()).json()["body"]
        ref = re.search(r"\((sha256:[0-9a-f]{64})\)", body).group(1)
        got = http.get(f"/v1/assets/{ref}", headers=auth())
        assert got.status_code == 200 and got.headers["content-type"] == "image/png" and got.content == png
        assert http.get(f"/v1/assets/{ref}").status_code == 401
        assert http.get("/v1/assets/sha256:zz", headers=auth()).status_code == 400
        assert http.get("/v1/assets/sha256:" + "0" * 64, headers=auth()).status_code == 404


def test_private_toggle_for_local_clients_only(parts):
    app, _ = parts
    with TestClient(app) as http:
        id = http.post("/v1/entries", headers=auth(), json={"type": "memory", "title": "秘密", "body": "中身"}).json()["id"]
        assert http.post(f"/v1/entries/{id}/private", headers=auth(EXT), json={"private": True}).status_code == 403
        got = http.post(f"/v1/entries/{id}/private", headers=auth(), json={"private": True})
        assert got.status_code == 200 and got.json() == {"id": id, "private": True}
        assert http.get(f"/v1/entries/{id}", headers=auth(EXT)).status_code == 404
        assert http.post(f"/v1/entries/{id}/private", headers=auth(), json={"private": False}).json()["private"] is False


def test_history_lists_commits(parts):
    app, service = parts
    with TestClient(app) as http:
        id = http.post("/v1/entries", headers=auth(), json={"type": "memory", "title": "履歴", "body": "一行目"}).json()["id"]
        service.git.flush_all()
        items = http.get(f"/v1/entries/{id}/history", headers=auth()).json()
        assert len(items) == 1 and "+" in items[0]["diff"] and "一行目" in items[0]["diff"]
        assert set(items[0]) == {"date", "author", "subject", "diff"}
        from datetime import datetime
        from app.index import JST
        assert abs((datetime.strptime(items[0]["date"], "%Y-%m-%d %H:%M").replace(tzinfo=JST)
                    - datetime.now(JST)).total_seconds()) < 120
        assert http.get("/v1/entries/01ZZZZZZZZZZZZZZZZZZZZZZZZ/history", headers=auth()).status_code == 404


def test_status_includes_embedder_or_none(parts):
    app, _ = parts
    with TestClient(app) as http:
        body = http.get("/v1/status", headers=auth()).json()
        assert "embedder" in body and body["embedder"] is None
