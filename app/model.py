"""One RAG entry: YAML front matter + Markdown body."""
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields

import yaml
from ulid import ULID

ID_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
TYPES = ("memory", "document")
STATUSES = ("active", "archive_pending")


class InvalidInput(ValueError):
    pass


class TooLarge(ValueError):
    pass


def new_id() -> str:
    return str(ULID())


def check_id(value: str) -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise InvalidInput("idの形式が正しくありません")
    return value


def normalize_text(s: str) -> str:
    """NFKC (full-width ASCII -> half-width, half-width kana -> full-width), tidy spaces."""
    s = unicodedata.normalize("NFKC", s)
    lines = [re.sub(r"[ \t　]+", " ", line).strip() for line in s.splitlines()]
    return "\n".join(lines).strip()


def normalize_tags(tags, aliases: dict[str, str]) -> list[str]:
    out = []
    for tag in tags or ():
        key = normalize_text(str(tag)).lower()
        key = aliases.get(key, key)
        if key and key not in out:
            out.append(key)
    return out


def load_aliases(path) -> dict[str, str]:
    """tag_aliases.yaml is `canonical: [alias, ...]`; returns normalized alias -> canonical."""
    try:
        raw = yaml.safe_load(open(path, encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}
    result = {}
    for canonical, names in raw.items():
        canon = normalize_text(str(canonical)).lower()
        for name in [canonical, *(names or [])]:
            result[normalize_text(str(name)).lower()] = canon
    return result


@dataclass
class Entry:
    id: str
    type: str
    title: str
    tags: list = field(default_factory=list)
    source: str | None = None
    created: str = ""
    updated: str = ""
    occurred: str | None = None
    author: str = ""
    private: bool = False
    images: list = field(default_factory=list)
    status: str = "active"
    summary: str | None = None
    body: str = ""

    def to_markdown(self) -> str:
        meta = {k: v for k, v in asdict(self).items() if k != "body"}
        head = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)
        return f"---\n{head}---\n{self.body}\n"

    @classmethod
    def from_markdown(cls, text: str) -> "Entry":
        if not text.startswith("---\n") or "\n---\n" not in text[4:]:
            raise InvalidInput("先頭の項目が見つかりません")
        head, body = text[4:].split("\n---\n", 1)
        meta = yaml.safe_load(head) or {}
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in meta.items() if k in names}
        for key in ("created", "updated", "occurred"):
            if values.get(key) is not None:
                values[key] = str(values[key])
        return cls(**values, body=body[:-1] if body.endswith("\n") else body)
