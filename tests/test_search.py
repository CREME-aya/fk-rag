from datetime import datetime, timedelta, timezone

from app.index import Filters, Index
from app.model import Entry, new_id
from app.search import Searcher

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 10, 15, 0, tzinfo=JST)


def add(index, body, created, vector=None):
    e = Entry(id=new_id(), type="memory", title="t", created=created, updated=created, author="a", body=body)
    index.upsert(e)
    if vector:
        index.store_vectors([(index.pending(10)[0][0], vector)])
    return e.id


def test_date_only_query_lists_range(tmp_path):
    index = Index(tmp_path / "i.sqlite", dim=2)
    old = add(index, "十二月一日のメモ", "2026-12-01T10:00:00+09:00")
    newer = add(index, "十二月五日のメモ", "2026-12-05T10:00:00+09:00")
    add(index, "今週のメモ", "2026-12-09T10:00:00+09:00")
    result = Searcher(index, None).search("先週", filters=Filters(include_private=True), now=NOW)
    assert [h.id for h in result.hits] == [newer, old]
    assert result.range[0] == datetime(2026, 11, 30, tzinfo=JST)


def test_rrf_merges_and_degrades(tmp_path):
    index = Index(tmp_path / "i.sqlite", dim=2)
    word = add(index, "Docker のスリープ設定", "2026-12-09T10:00:00+09:00", [0.0, 1.0])
    meaning = add(index, "コンテナが無いときに眠る", "2026-12-09T11:00:00+09:00", [1.0, 0.0])
    result = Searcher(index, lambda q: [1.0, 0.0]).search("Docker のスリープ設定", filters=Filters(include_private=True), now=NOW)
    assert result.semantic and set(h.id for h in result.hits) == {word, meaning}

    def broken(q):
        raise ConnectionError("embedder down")

    for embed in (None, broken):
        result = Searcher(index, embed).search("Docker のスリープ設定", filters=Filters(include_private=True), now=NOW)
        assert not result.semantic and [h.id for h in result.hits] == [word]
