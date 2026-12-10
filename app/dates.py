"""Japanese relative date expressions -> [start, end) in JST. Rule-based, no model."""
import re
import unicodedata
from datetime import datetime, timedelta, timezone

JST = timezone(timedelta(hours=9))
SEASONS = {"春": (3, 6), "夏": (6, 9), "秋": (9, 12), "冬": (12, 15)}


def _day(now):
    return now.astimezone(JST).replace(hour=0, minute=0, second=0, microsecond=0)


def _month(year, month):
    year += (month - 1) // 12
    return datetime(year, (month - 1) % 12 + 1, 1, tzinfo=JST)


def _span(match, now):
    today = _day(now)
    week = today - timedelta(days=today.weekday())
    year = today.year
    g = match.groupdict()
    if g.get("season_year"):
        base = year - 1 if g["season_year"] in ("去年", "昨年") else year
        first, last = SEASONS[g["season"]]
        return _month(base, first), _month(base, last)
    word = g.get("word")
    if word:
        return {
            "今日": (today, today + timedelta(days=1)),
            "昨日": (today - timedelta(days=1), today),
            "一昨日": (today - timedelta(days=2), today - timedelta(days=1)),
            "今週": (week, week + timedelta(days=7)),
            "先週": (week - timedelta(days=7), week),
            "今月": (_month(year, today.month), _month(year, today.month + 1)),
            "先月": (_month(year, today.month - 1), _month(year, today.month)),
            "今年": (_month(year, 1), _month(year + 1, 1)),
            "去年": (_month(year - 1, 1), _month(year, 1)),
            "昨年": (_month(year - 1, 1), _month(year, 1)),
        }[word]
    if g.get("days"):
        start = today - timedelta(days=int(g["days"]))
        return start, start + timedelta(days=1)
    if g.get("weeks"):
        start = week - timedelta(days=7 * int(g["weeks"]))
        return start, start + timedelta(days=7)
    if g.get("month"):
        month = int(g["month"])
        if not 1 <= month <= 12:
            return None
        base = year - 1 if month > today.month else year
        return _month(base, month), _month(base, month + 1)
    return None


PATTERN = re.compile(
    r"(?:(?P<season_year>去年|昨年|今年)の(?P<season>[春夏秋冬])"
    r"|(?P<word>一昨日|昨日|今日|先週|今週|先月|今月|去年|昨年|今年)"
    r"|(?P<days>\d{1,3})日前"
    r"|(?P<weeks>\d{1,2})週間前"
    r"|(?<!\d)(?P<month>\d{1,2})月)"
    r"(?:の)?")


def parse_relative(text: str, now: datetime):
    text = unicodedata.normalize("NFKC", text or "")
    match = PATTERN.search(text)
    if not match:
        return text.strip(), None
    span = _span(match, now)
    if span is None:
        return text.strip(), None
    rest = (text[:match.start()] + " " + text[match.end():]).strip()
    return re.sub(r"\s+", " ", rest), span
