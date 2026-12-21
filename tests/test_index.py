from datetime import datetime, timedelta, timezone

from app.index import Filters, Index
from app.model import Entry, new_id

JST = timezone(timedelta(hours=9))


def entry(body, **kw):
    base = dict(id=new_id(), type="memory", title=kw.pop("title", "題名"), tags=["subpc"], source="会話",
                created="2026-12-10T18:00:00+09:00", updated="2026-12-10T18:00:00+09:00",
                author="mainpc-local (m)", body=body)
    base.update(kw)
    return Entry(**base)


def make(tmp_path):
    return Index(tmp_path / "index.sqlite", dim=4)


def ids(hits):
    return [h.id for h in hits]


ALL = Filters(include_private=True)


def test_fts_japanese_and_english(tmp_path):
    index = make(tmp_path)
    e = entry("subPC の自動スリープは Docker のコンテナが無いときに動く")
    index.upsert(e)
    assert ids(index.fts("自動スリープ", filters=ALL, limit=5)) == [e.id]
    assert ids(index.fts("Docker", filters=ALL, limit=5)) == [e.id]


def test_short_query_falls_back_to_like(tmp_path):
    index = make(tmp_path)
    e = entry("猫の設定をした")
    index.upsert(e)
    assert ids(index.fts("猫", filters=ALL, limit=5)) == [e.id]
    assert ids(index.fts("設定", filters=ALL, limit=5)) == [e.id]


def test_private_and_archive_filters(tmp_path):
    index = make(tmp_path)
    secret, gone = entry("秘密の内容です", private=True), entry("消える内容です", status="archive_pending")
    index.upsert(secret)
    index.upsert(gone)
    assert index.fts("内容です", filters=Filters(include_private=False), limit=5) == []
    assert ids(index.fts("内容です", filters=ALL, limit=5)) == [secret.id]


def test_occurred_preferred_for_dates(tmp_path):
    index = make(tmp_path)
    e = entry("先週の出来事のまとめ", occurred="2026-12-02")
    index.upsert(e)
    last_week = Filters(include_private=True, start=datetime(2026, 12, 1, tzinfo=JST), end=datetime(2026, 12, 8, tzinfo=JST))
    assert ids(index.fts("出来事", filters=last_week, limit=5)) == [e.id]
    assert ids(index.recent(last_week, limit=5)) == [e.id]
    this_week = Filters(include_private=True, start=datetime(2026, 12, 8, tzinfo=JST), end=datetime(2026, 12, 15, tzinfo=JST))
    assert index.fts("出来事", filters=this_week, limit=5) == []


def test_pending_lifecycle(tmp_path):
    index = make(tmp_path)
    e = entry("ベクトルにする本文")
    index.upsert(e)
    pending = index.pending(10)
    assert len(pending) == 1 and index.pending_count() == 1
    index.store_vectors([(pending[0][0], [1.0, 0.0, 0.0, 0.0])])
    assert index.pending_count() == 0
    assert ids(index.knn([1.0, 0.0, 0.0, 0.0], filters=ALL, limit=5)) == [e.id]
    e.body = "書き直した本文"
    index.upsert(e)  # a changed text requeues
    assert index.pending_count() == 1 and index.knn([1.0, 0, 0, 0], filters=ALL, limit=5) == []


def test_vectors_are_kept_unless_title_or_text_changes(tmp_path):
    index = make(tmp_path)
    e = entry("本文です", private=True)
    index.upsert(e)
    index.store_vectors([(i, [1.0, 0.0, 0.0, 0.0]) for i, _ in index.pending(10)])
    e.private, e.tags = False, ["別のタグ"]
    index.upsert(e)
    assert index.pending_count() == 0
    assert ids(index.fts("本文です", filters=Filters(include_private=False), limit=5)) == [e.id]
    e.title = "新しい題名"
    index.upsert(e)
    assert index.pending_count() == 1
    index.store_vectors([(i, [1.0, 0.0, 0.0, 0.0]) for i, _ in index.pending(10)])
    e.body = "書き換えた本文です"
    index.upsert(e)
    assert index.pending_count() == 1
