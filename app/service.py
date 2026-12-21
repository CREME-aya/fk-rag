"""All reads and writes go through here: validation, permissions, files, index, git, op log."""
import dataclasses
import difflib
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.gitrepo import GitRepo
from app.index import Filters, Index
from app.model import (TYPES, Entry, InvalidInput, TooLarge, load_aliases, new_id, normalize_tags,
                       normalize_text)
from app.oplog import OpLog
from app.search import Searcher
from app.store import Store

JST = timezone(timedelta(hours=9))
EDITABLE = {"title", "body", "tags", "source", "occurred", "summary", "private"}
DUPLICATE_RATIO = 0.9


class Conflict(Exception):
    pass


class NotFound(Exception):
    pass


class RateLimited(Exception):
    pass


@dataclass(frozen=True)
class Actor:
    client: object  # app.config.Client
    model: str

    @property
    def author(self) -> str:
        return f"{self.client.name} ({self.model})"


def dir_bytes(*paths) -> int:
    total = 0
    for root in paths:
        if root.exists():
            total += sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return total


class RagService:
    def __init__(self, settings, store, index, git, oplog, searcher, *, aliases=None, now=None):
        self.settings, self.store, self.index, self.git = settings, store, index, git
        self.oplog, self.searcher = oplog, searcher
        self.aliases = aliases or {}
        self.now = now or (lambda: datetime.now(JST))
        self.lock = threading.RLock()
        self.writes: dict[str, deque] = {}
        self.usage = lambda: dir_bytes(settings.repo_dir, settings.assets_dir)

    # --- helpers -------------------------------------------------------------
    def _check_rate(self, actor):
        if not actor.client.external:
            return
        now = time.monotonic()
        recent = self.writes.setdefault(actor.client.name, deque())
        while recent and now - recent[0] > 3600:
            recent.popleft()
        if len(recent) >= self.settings.external_writes_per_hour:
            raise RateLimited("書き込みの上限（1時間あたり%d件）を超えました" % self.settings.external_writes_per_hour)
        recent.append(now)

    def _visible(self, actor, entry):
        if entry is None or (entry.private and actor.client.external):
            raise NotFound("記事が見つかりません")
        return entry

    def _check_body(self, body):
        if len(body.encode("utf-8")) > self.settings.max_body_bytes:
            raise TooLarge("本文は1MBまでです")

    def _save(self, actor, entry, action, summary):
        path = self.store.write(entry)
        self.index.upsert(entry)
        self.git.record(path, actor.author, action)
        self.oplog.record(actor.client.name, actor.model, action, [entry.id], summary, at=self.now())

    def _attach(self, images):
        if not images:
            return [], ""
        if self.usage() >= self.settings.image_limit_bytes:
            raise TooLarge("容量の上限に近いため、新しい画像は受け付けていません")
        refs, lines = [], []
        for data, caption in images:
            caption = normalize_text(caption or "")
            if not caption:
                raise InvalidInput("画像には説明文が必要です")
        for data, caption in images:
            ref = self.store.save_asset(data)
            refs.append(ref)
            lines.append(f"![{normalize_text(caption)}]({ref})")
        return refs, "\n\n" + "\n\n".join(lines)

    def _duplicate_of(self, title, body):
        candidates = self.index.fts(title, filters=Filters(include_private=True), limit=5) if len(title) >= 3 else []
        candidates += self.index.fts(body[:30], filters=Filters(include_private=True), limit=5) if len(body[:30]) >= 3 else []
        for hit in candidates:
            existing = self.store.read(hit.id)
            if existing and existing.type == "memory" and \
                    difflib.SequenceMatcher(None, normalize_text(existing.body), body).ratio() >= DUPLICATE_RATIO:
                return existing.id
        return None

    # --- operations ----------------------------------------------------------
    def create(self, actor, *, type, title, body, tags=(), source=None, occurred=None, summary=None,
               private=False, images=()) -> dict:
        if type not in TYPES:
            raise InvalidInput("typeはmemoryかdocumentです")
        title, body = normalize_text(title or ""), normalize_text(body or "")
        if not title or not body:
            raise InvalidInput("題名と本文は必須です")
        self._check_body(body)
        with self.lock:
            if type == "memory":
                duplicate = self._duplicate_of(title, body)
                if duplicate:
                    return {"id": None, "duplicate_of": duplicate}
            self._check_rate(actor)
            refs, image_lines = self._attach(images)
            stamp = self.now().isoformat()
            entry = Entry(id=new_id(), type=type, title=title, tags=normalize_tags(tags, self.aliases),
                          source=source, created=stamp, updated=stamp, occurred=occurred, author=actor.author,
                          private=bool(private), images=refs, summary=normalize_text(summary) if summary else None,
                          body=body + image_lines)
            self._save(actor, entry, "create", title)
        return {"id": entry.id, "duplicate_of": None}

    def update(self, actor, id, *, expected_updated: str, **fields) -> dict:
        unknown = set(fields) - EDITABLE
        if unknown:
            raise InvalidInput("変更できない項目です: " + ", ".join(sorted(unknown)))
        with self.lock:
            entry = self._visible(actor, self.store.read(id))
            if entry.updated != expected_updated:
                raise Conflict("ほかの書き込みで更新されています。取得し直してください")
            self._check_rate(actor)
            for key, value in fields.items():
                if key in ("title", "body", "summary") and value is not None:
                    value = normalize_text(value)
                if key == "tags":
                    value = normalize_tags(value, self.aliases)
                setattr(entry, key, value)
            if not entry.title or not entry.body:
                raise InvalidInput("題名と本文は必須です")
            self._check_body(entry.body)
            entry.updated = self.now().isoformat()
            entry.author = actor.author
            self._save(actor, entry, "update", entry.title)
        return {"id": entry.id, "updated": entry.updated}

    def archive(self, actor, id, reason: str) -> dict:
        with self.lock:
            entry = self._visible(actor, self.store.read(id))
            self._check_rate(actor)
            entry.status = "archive_pending"
            entry.updated = self.now().isoformat()
            self._save(actor, entry, "archive", f"{entry.title}：{reason}")
        return {"id": id, "status": entry.status}

    def set_private(self, actor, id, private: bool) -> dict:
        with self.lock:
            entry = self._visible(actor, self.store.read(id))
            entry.private = bool(private)
            entry.updated = self.now().isoformat()
            self._save(actor, entry, "private" if private else "public", entry.title)
        return {"id": id, "private": entry.private}

    def get(self, actor, id) -> Entry:
        return self._visible(actor, self.store.read(id))

    def _filters(self, actor, types=None, tags=None, *, sources=None, authors=None, start=None, end=None,
                 archived=False, source_prefixes=None, models=None):
        """start/end are YYYY-MM-DD in JST; end is inclusive (the whole day)."""
        return Filters(include_private=not actor.client.external, types=set(types) if types else None,
                       tags=set(normalize_tags(tags, self.aliases)) if tags else None,
                       sources=set(sources) if sources else None, authors=set(authors) if authors else None,
                       start=_day(start, "開始日"), end=_day(end, "終了日", next_day=True),
                       include_archived=bool(archived),
                       source_prefixes=set(source_prefixes) if source_prefixes else None,
                       models=set(models) if models else None)

    def search(self, actor, query, *, types=None, tags=None, limit=10, **filters):
        result = self.searcher.search(query or "", filters=self._filters(actor, types, tags, **filters),
                                      limit=max(1, min(int(limit), 50)), now=self.now())
        self.oplog.record(actor.client.name, actor.model, "search", [h.id for h in result.hits],
                          query or "", at=self.now())
        return result

    def browse(self, actor, *, types=None, tags=None, limit=50, offset=0, order="new", **filters) -> dict:
        """List entries (no query) with filters, newest or oldest first, a page at a time."""
        if order not in ("new", "old"):
            raise InvalidInput("orderはnewかoldです")
        f = self._filters(actor, types, tags, **filters)
        return {"hits": self.index.recent(f, max(1, min(int(limit), 100)), offset=max(0, int(offset)), order=order),
                "total": self.index.count(f)}

    def facets(self, actor, *, types=None, tags=None, **filters) -> dict:
        """Filter candidates narrowed by the current filters. The type counts ignore the type filter, and the
        timeline ignores the date range: per day inside one month, otherwise per month over all time."""
        f = self._filters(actor, types, tags, **filters)
        result = self.index.facets(f)
        result["types"] = self.index.type_counts(dataclasses.replace(f, types=None))
        one_month = (f.start is not None and f.end is not None and f.start.day == 1
                     and (f.end - timedelta(seconds=1)).strftime("%Y-%m") == f.start.strftime("%Y-%m"))
        undated = dataclasses.replace(f, start=None, end=None)
        if one_month:
            undated = dataclasses.replace(undated, start=f.start, end=f.end)
        result["timeline"] = {"unit": "day" if one_month else "month",
                              "bins": self.index.timeline(undated, "day" if one_month else "month")}
        return result

    def recent(self, actor, limit=20):
        return self.index.recent(self._filters(actor), max(1, min(int(limit), 100)))

    def status(self) -> dict:
        used = self.usage()
        return {"pending": self.index.pending_count(), "entries": self.index.entry_count(), "bytes_used": used,
                "warn": used >= self.settings.warn_bytes, "images_blocked": used >= self.settings.image_limit_bytes}


def _day(value, label, *, next_day=False):
    if not value:
        return None
    from datetime import datetime, timedelta
    from app.dates import JST
    try:
        day = datetime.strptime(str(value), "%Y-%m-%d").replace(tzinfo=JST)
    except ValueError:
        raise InvalidInput(f"{label}はYYYY-MM-DDで指定してください") from None
    return day + timedelta(days=1) if next_day else day


def build_service(settings, *, embed) -> RagService:
    store = Store(settings)
    index = Index(settings.index_db, settings.embed_dim)
    git = GitRepo(settings.repo_dir, interval=settings.commit_interval_seconds, batch=settings.commit_batch)
    git.ensure()
    return RagService(settings, store, index, git, OpLog(settings.ops_db), Searcher(index, embed),
                      aliases=load_aliases(settings.data_dir / "tag_aliases.yaml"))
