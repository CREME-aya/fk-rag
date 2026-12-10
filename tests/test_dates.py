from datetime import datetime, timedelta, timezone

import pytest

from app.dates import parse_relative

JST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 10, 15, 0, tzinfo=JST)  # Thursday


def d(y, m, day):
    return datetime(y, m, day, tzinfo=JST)


@pytest.mark.parametrize("text,start,end", [
    ("今日", d(2026, 12, 10), d(2026, 12, 11)),
    ("昨日", d(2026, 12, 9), d(2026, 12, 10)),
    ("一昨日", d(2026, 12, 8), d(2026, 12, 9)),
    ("3日前", d(2026, 12, 7), d(2026, 12, 8)),
    ("2週間前", d(2026, 11, 23), d(2026, 11, 30)),
    ("先週", d(2026, 11, 30), d(2026, 12, 7)),
    ("今週", d(2026, 12, 7), d(2026, 12, 14)),
    ("先月", d(2026, 11, 1), d(2026, 12, 1)),
    ("今月", d(2026, 12, 1), d(2027, 1, 1)),
    ("去年", d(2025, 1, 1), d(2026, 1, 1)),
    ("今年", d(2026, 1, 1), d(2027, 1, 1)),
    ("12月", d(2026, 12, 1), d(2027, 1, 1)),
    ("去年の夏", d(2025, 6, 1), d(2025, 9, 1)),
])
def test_relative_expressions(text, start, end):
    rest, span = parse_relative(text, NOW)
    assert span == (start, end) and rest == ""


def test_text_remains():
    rest, span = parse_relative("先週の subPC のスリープ", NOW)
    assert rest == "subPC のスリープ" and span == (d(2026, 11, 30), d(2026, 12, 7))
    assert parse_relative("Docker の設定", NOW) == ("Docker の設定", None)
