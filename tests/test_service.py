import pytest

from app.config import Client
from app.model import TooLarge, InvalidInput
from app.service import Actor, Conflict, NotFound, RateLimited, build_service

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
LOCAL = Actor(Client("mainpc-local", "a" * 64, False), "qwen")
OTHER = Actor(Client("mainpc-2", "b" * 64, False), "llama")
CLAUDE = Actor(Client("claude", "c" * 64, True), "opus")


@pytest.fixture
def svc(settings):
    service = build_service(settings, embed=None)
    service.usage = lambda: 0
    return service


def test_create_writes_file_index_log_and_author(svc, settings):
    out = svc.create(LOCAL, type="memory", title="スリープ方針", body="ゲームが無ければ眠る", tags=["サブPC"])
    entry = svc.store.read(out["id"])
    assert entry.author == "mainpc-local (qwen)" and entry.status == "active"
    assert [h.id for h in svc.search(LOCAL, "ゲームが無ければ").hits] == [out["id"]]
    assert svc.oplog.query(action="create")[0]["client"] == "mainpc-local"
    svc.git.flush_all()
    assert "mainpc-local (qwen)" in svc.git.git("log", "--format=%an")


def test_stale_update_conflicts(svc):
    out = svc.create(LOCAL, type="memory", title="版の競合", body="最初の内容")
    seen = svc.get(LOCAL, out["id"]).updated
    svc.update(LOCAL, out["id"], expected_updated=seen, body="一人目の更新")
    with pytest.raises(Conflict):
        svc.update(OTHER, out["id"], expected_updated=seen, body="二人目の更新")
    assert svc.get(LOCAL, out["id"]).body == "一人目の更新"


def test_duplicate_memory_returns_existing(svc):
    first = svc.create(LOCAL, type="memory", title="好きな色", body="利用者の好きな色は朱色です")
    second = svc.create(LOCAL, type="memory", title="好きな色", body="利用者の好きな色は朱色です。")
    assert second == {"id": None, "duplicate_of": first["id"]}


def test_archive_is_pending_only(svc):
    out = svc.create(LOCAL, type="memory", title="消す候補", body="アーカイブされる内容")
    svc.archive(LOCAL, out["id"], reason="古い")
    assert svc.search(LOCAL, "アーカイブされる").hits == []
    assert svc.store.read(out["id"]).status == "archive_pending"


def test_external_cannot_see_private(svc):
    out = svc.create(LOCAL, type="memory", title="非公開の話", body="外部に出さない内容", private=True)
    assert svc.search(CLAUDE, "外部に出さない").hits == []
    assert svc.recent(CLAUDE, 10) == []
    with pytest.raises(NotFound):
        svc.get(CLAUDE, out["id"])
    assert svc.get(LOCAL, out["id"]).private is True


def test_external_rate_limit(svc):
    for i in range(60):
        svc.create(CLAUDE, type="document", title=f"資料{i}", body=f"本文その{i}番目の資料")
    with pytest.raises(RateLimited):
        svc.create(CLAUDE, type="document", title="61", body="上限を超える")
    for i in range(61):
        svc.create(LOCAL, type="document", title=f"内部{i}", body=f"内部の資料その{i}")


def test_images_need_caption_and_capacity(svc, settings):
    with pytest.raises(InvalidInput):
        svc.create(LOCAL, type="document", title="図", body="図の説明", images=[(PNG, "")])
    out = svc.create(LOCAL, type="document", title="図", body="図の説明", images=[(PNG, "構成図")])
    assert svc.store.read(out["id"]).images[0].startswith("sha256:")
    svc.usage = lambda: settings.image_limit_bytes
    with pytest.raises(TooLarge):
        svc.create(LOCAL, type="document", title="図2", body="図", images=[(PNG, "構成図")])
    assert svc.create(LOCAL, type="memory", title="文章だけ", body="文章は受け付ける")["id"]
    assert svc.status()["images_blocked"] is True


def test_rejects_oversized_body(svc, settings):
    with pytest.raises(TooLarge):
        svc.create(LOCAL, type="document", title="大きい", body="a" * (settings.max_body_bytes + 1))


def test_search_is_logged_without_body(svc):
    out = svc.create(LOCAL, type="memory", title="ログ確認", body="秘密の本文テキスト")
    svc.search(CLAUDE, "秘密の本文")
    row = svc.oplog.query(action="search")[0]
    assert row["client"] == "claude" and "秘密の本文テキスト" not in str(row)
    assert out["id"] in row["targets"]
