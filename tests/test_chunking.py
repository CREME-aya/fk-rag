from app.chunking import chunk


def test_chunks_prefer_headings_and_bounds():
    body = "\n\n".join(f"## 見出し{i}\n" + "あ" * 650 for i in range(3)) + "\n\n" + "い" * 50
    parts = chunk(body)
    assert all(len(p) <= 800 for p in parts)
    assert [p.startswith("## 見出し") for p in parts] == [True] * len(parts)
    assert parts[-1].endswith("い" * 50)  # short tail joins the previous chunk


def test_long_section_is_split_and_short_body_kept():
    parts = chunk("う" * 2000)
    assert all(500 <= len(p) <= 800 for p in parts[:-1]) and sum(map(len, parts)) == 2000
    assert chunk("短いメモ") == ["短いメモ"]
