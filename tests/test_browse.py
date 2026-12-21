"""Browsing and filtering: list with filters, paging and order; filter candidates (facets); API parameters."""
import pytest
from fastapi.testclient import TestClient

from app.service import Actor, build_service
from app.config import Client
from tests.test_api import TOKEN, auth, digest

LOCAL = Actor(Client("mainpc-local", "x", False), "qwen")
CLAUDE = Actor(Client("claude", "y", True), "claude-opus-5-5")


@pytest.fixture
def svc(settings):
    service = build_service(settings, embed=None)
    service.usage = lambda: 0
    service.create(LOCAL, type="document", title="電源の資料", body="スリープの仕様", tags=["サブPC", "電源"],
                   source="https://example.com/power", occurred="2026-11-03")
    service.create(LOCAL, type="memory", title="ゲームのメモ", body="マイクラの設定", tags=["ゲーム"],
                   occurred="2026-12-01")
    service.create(CLAUDE, type="document", title="会議の記録", body="議事録", tags=["サブPC"],
                   source="会議", occurred="2026-12-05")
    service.create(LOCAL, type="memory", title="秘密", body="非公開のメモ", tags=["サブPC"], private=True,
                   occurred="2026-12-06")
    return service


def titles(hits):
    return [h.title for h in hits]


def test_browse_newest_first_with_total_and_paging(svc):
    page = svc.browse(LOCAL, limit=2, offset=0)
    assert page["total"] == 4 and titles(page["hits"]) == ["秘密", "会議の記録"]
    page = svc.browse(LOCAL, limit=2, offset=2)
    assert titles(page["hits"]) == ["ゲームのメモ", "電源の資料"]


def test_browse_oldest_first(svc):
    assert titles(svc.browse(LOCAL, order="old", limit=1)["hits"]) == ["電源の資料"]


def test_browse_filters_combine(svc):
    page = svc.browse(LOCAL, tags=["サブPC"], types=["document"])
    assert sorted(titles(page["hits"])) == ["会議の記録", "電源の資料"] and page["total"] == 2
    assert titles(svc.browse(LOCAL, sources=["会議"])["hits"]) == ["会議の記録"]
    assert titles(svc.browse(LOCAL, authors=["claude"])["hits"]) == ["会議の記録"]


def test_browse_date_range_is_inclusive_by_day(svc):
    page = svc.browse(LOCAL, start="2026-12-01", end="2026-12-05")
    assert sorted(titles(page["hits"])) == ["ゲームのメモ", "会議の記録"]


def test_bad_date_is_invalid_input(svc):
    from app.model import InvalidInput
    with pytest.raises(InvalidInput):
        svc.browse(LOCAL, start="12/01")


def test_search_accepts_the_same_filters(svc):
    hits = svc.search(LOCAL, "資料", authors=["mainpc-local"], start="2026-11-01", end="2026-11-30").hits
    assert titles(hits) == ["電源の資料"]


def test_external_client_never_sees_private_in_browse_or_facets(svc):
    assert "秘密" not in titles(svc.browse(CLAUDE)["hits"])
    facets = svc.facets(CLAUDE)
    assert dict(facets["tags"])["サブpc"] == 2


def test_facets_list_tags_sources_authors_with_counts(svc):
    facets = svc.facets(LOCAL)
    assert facets["tags"][0] == ["サブpc", 3]
    assert ["ゲーム", 1] in facets["tags"]
    assert sorted(facets["sources"]) == [["https://example.com/power", 1], ["会議", 1]]
    assert sorted(facets["authors"]) == [["claude", 1], ["mainpc-local", 3]]
    assert facets["types"] == {"document": 2, "memory": 2}


def test_api_entries_list_and_facets(settings):
    from app.api import create_app
    clients = {digest(TOKEN): Client("mainpc-local", digest(TOKEN), False)}
    service = build_service(settings, embed=None)
    service.usage = lambda: 0
    service.create(LOCAL, type="memory", title="一", body="本文一", tags=["a"], occurred="2026-12-01")
    service.create(LOCAL, type="memory", title="二", body="本文二", tags=["b"], occurred="2026-12-02")
    with TestClient(create_app(settings, clients, service)) as http:
        body = http.get("/v1/entries", params={"tag": "a"}, headers=auth()).json()
        assert body["total"] == 1 and body["hits"][0]["title"] == "一"
        body = http.get("/v1/entries", params={"order": "old", "limit": 1, "offset": 1}, headers=auth()).json()
        assert body["total"] == 2 and body["hits"][0]["title"] == "二"
        assert http.get("/v1/entries", params={"from": "2026-13-01"}, headers=auth()).status_code == 400
        assert http.get("/v1/entries", params={"order": "sideways"}, headers=auth()).status_code == 400
        hits = http.get("/v1/search", params={"q": "本文", "from": "2026-12-02", "to": "2026-12-02"},
                        headers=auth()).json()["hits"]
        assert [h["title"] for h in hits] == ["二"]
        facets = http.get("/v1/facets", headers=auth()).json()
        assert ["a", 1] in facets["tags"]


def test_facets_follow_current_filters(svc):
    facets = svc.facets(LOCAL, types=["memory"])
    assert facets["types"] == {"document": 2, "memory": 2}  # the type list itself ignores the type filter
    assert dict(facets["tags"]) == {"サブpc": 1, "ゲーム": 1}


def test_timeline_months_over_all_time_ignoring_dates(svc):
    timeline = svc.facets(LOCAL, start="2026-11-01", end="2026-12-31")["timeline"]  # spans two months
    assert timeline == {"unit": "month", "bins": [["2026-11", 1], ["2026-12", 3]]}


def test_timeline_days_inside_one_month(svc):
    timeline = svc.facets(LOCAL, start="2026-12-01", end="2026-12-31")["timeline"]
    assert timeline["unit"] == "day"
    assert timeline["bins"] == [["2026-12-01", 1], ["2026-12-05", 1], ["2026-12-06", 1]]


def test_api_facets_accept_filters(settings):
    from app.api import create_app
    clients = {digest(TOKEN): Client("mainpc-local", digest(TOKEN), False)}
    service = build_service(settings, embed=None)
    service.usage = lambda: 0
    service.create(LOCAL, type="memory", title="一", body="本文一", tags=["a"], occurred="2026-12-01")
    service.create(LOCAL, type="document", title="二", body="本文二", tags=["b"], occurred="2026-12-02")
    with TestClient(create_app(settings, clients, service)) as http:
        facets = http.get("/v1/facets", params={"type": "document"}, headers=auth()).json()
        assert facets["tags"] == [["b", 1]] and facets["timeline"]["unit"] == "month"


def test_hits_carry_summary(svc):
    svc.create(LOCAL, type="document", title="要約つき", body="本文", summary="短い要約です。", occurred="2026-12-07")
    hit = next(h for h in svc.browse(LOCAL)["hits"] if h.title == "要約つき")
    assert hit.summary == "短い要約です。"


def test_hits_carry_source(svc):
    hit = next(h for h in svc.browse(LOCAL)["hits"] if h.title == "電源の資料")
    assert hit.source == "https://example.com/power"


def test_filter_by_source_prefix_and_model(svc):
    svc.create(LOCAL, type="document", title="コーデックス", body="本文", source="codex://threads/abc", occurred="2026-12-08")
    assert [h.title for h in svc.browse(LOCAL, source_prefixes=["codex://"])["hits"]] == ["コーデックス"]
    assert [h.title for h in svc.browse(LOCAL, models=["claude-opus-5-5"])["hits"]] == ["会議の記録"]


def test_facets_count_source_schemes_and_models(svc):
    svc.create(LOCAL, type="document", title="コーデックス", body="本文", source="codex://threads/abc", occurred="2026-12-08")
    facets = svc.facets(LOCAL)
    assert dict(facets["schemes"])["codex://"] == 1 and dict(facets["schemes"])["https://"] == 1
    assert dict(facets["models"]) == {"qwen": 4, "claude-opus-5-5": 1}


def test_api_accepts_source_prefix_and_model(settings):
    from app.api import create_app
    clients = {digest(TOKEN): Client("mainpc-local", digest(TOKEN), False)}
    service = build_service(settings, embed=None)
    service.usage = lambda: 0
    service.create(LOCAL, type="memory", title="一", body="本文一", source="codex://x", occurred="2026-12-01")
    service.create(LOCAL, type="memory", title="二", body="本文二", source="chatgpt://y", occurred="2026-12-02")
    with TestClient(create_app(settings, clients, service)) as http:
        body = http.get("/v1/entries", params={"source_prefix": "chatgpt://"}, headers=auth()).json()
        assert [h["title"] for h in body["hits"]] == ["二"] and body["hits"][0]["source"] == "chatgpt://y"
        assert http.get("/v1/entries", params={"model": "qwen"}, headers=auth()).json()["total"] == 2
