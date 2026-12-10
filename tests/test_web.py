import pytest
from fastapi.testclient import TestClient

from app.config import Client
from app.service import Actor, build_service
from app.web import create_web

LOCAL = Actor(Client("mainpc-local", "a" * 64, False), "qwen")


def down(query):
    raise ConnectionError("embedder down")


@pytest.fixture
def env(settings):
    service = build_service(settings, embed=None)
    web = create_web(settings, embed=down, set_private=lambda id, value: service.set_private(
        Actor(Client("web", "", False), "human"), id, value))
    return service, TestClient(web)


def test_search_page_shows_both_dates_and_highlight(env):
    service, http = env
    service.create(LOCAL, type="memory", title="スリープの件", body="subPC の自動スリープを直した", occurred="2026-12-03")
    page = http.get("/", params={"q": "自動スリープ"}).text
    assert "<mark>自動スリープ</mark>" in page
    assert "2026-12-03" in page and "作成" in page and "出来事" in page


def test_keyword_only_notice_when_embedder_down(env):
    service, http = env
    service.create(LOCAL, type="memory", title="通知", body="キーワードだけで見つかる本文")
    assert "キーワード検索のみ" in http.get("/", params={"q": "キーワードだけで"}).text


def test_entry_markdown_is_sanitized(env):
    service, http = env
    out = service.create(LOCAL, type="document", title="危険な本文", body="前<script>alert(1)</script>後 **太字**")
    page = http.get(f"/e/{out['id']}").text
    assert "<script>alert(1)" not in page and "<strong>太字</strong>" in page


def test_history_shows_diff(env):
    service, http = env
    out = service.create(LOCAL, type="memory", title="履歴", body="変更前の文章です")
    seen = service.get(LOCAL, out["id"]).updated
    service.git.flush_all()
    service.update(LOCAL, out["id"], expected_updated=seen, body="変更後の文章です")
    service.git.flush_all()
    page = http.get(f"/e/{out['id']}").text
    assert "-変更前の文章です" in page and "+変更後の文章です" in page and "mainpc-local (qwen)" in page


def test_private_toggle_is_logged(env):
    service, http = env
    out = service.create(LOCAL, type="memory", title="切替", body="非公開にする記事")
    response = http.post(f"/e/{out['id']}/private", data={"private": "1"}, follow_redirects=False)
    assert response.status_code == 303
    assert service.store.read(out["id"]).private is True
    assert service.oplog.query(action="private")[0]["client"] == "web"
    assert "private" in http.get("/log").text


def test_asset_rejects_bad_ref(env):
    _, http = env
    assert http.get("/asset/sha256:zz").status_code == 400
    assert http.get("/asset/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
