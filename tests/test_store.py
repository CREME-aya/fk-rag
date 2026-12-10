import pytest

from app.model import Entry, InvalidInput, TooLarge, new_id, normalize_tags, normalize_text
from app.store import Store

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32


def entry(**kw):
    base = dict(id=new_id(), type="memory", title="自動スリープの方針", tags=["subpc"], source="会話",
                created="2026-12-10T18:00:00+09:00", updated="2026-12-10T18:00:00+09:00", occurred=None,
                author="mainpc-local (qwen)", private=False, images=[], status="active", summary=None,
                body="subPC は Docker のコンテナが無ければ眠る。\n\nEnglish line too.")
    base.update(kw)
    return Entry(**base)


def test_roundtrip_markdown():
    e = entry(occurred="2026-12-03", images=["sha256:" + "a" * 64], summary="要約")
    assert Entry.from_markdown(e.to_markdown()) == e


def test_paths_follow_layout(settings):
    store = Store(settings)
    e = entry()
    path = store.write(e)
    assert path == settings.repo_dir / "memory" / "2026" / "12" / f"{e.id}.md"
    assert store.read(e.id) == e
    doc = entry(type="document")
    assert store.write(doc).parent == settings.repo_dir / "docs" / "2026" / "12"


def test_rejects_bad_ids_and_assets(settings):
    store = Store(settings)
    with pytest.raises(InvalidInput):
        store.read("../x")
    with pytest.raises(InvalidInput):
        store.asset_path("sha256:zz")
    with pytest.raises(InvalidInput):
        store.save_asset(b"not an image at all")
    with pytest.raises(TooLarge):
        store.save_asset(PNG + b"\0" * (settings.max_image_bytes + 1 - len(PNG)))
    assert not settings.assets_dir.exists() or not any(settings.assets_dir.rglob("*.*"))


def test_same_image_saved_once(settings):
    store = Store(settings)
    a, b = store.save_asset(PNG), store.save_asset(PNG)
    assert a == b and a.startswith("sha256:")
    assert store.asset_path(a).name.endswith(".png")
    assert len(list(settings.assets_dir.rglob("*.png"))) == 1


def test_normalize():
    assert normalize_text("ＡＢＣ１２３  テスト ") == "ABC123 テスト"


def test_tag_aliases():
    assert normalize_tags(["サブPC", "SubPC", "subpc"], {"サブpc": "subpc"}) == ["subpc"]
