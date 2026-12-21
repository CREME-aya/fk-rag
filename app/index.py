"""SQLite search index derived from the repo: entries, chunks, FTS5 trigram, sqlite-vec vectors."""
import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import sqlite_vec

from app.chunking import chunk

JST = timezone(timedelta(hours=9))


@dataclass
class Filters:
    include_private: bool
    types: set | None = None
    tags: set | None = None
    start: datetime | None = None
    end: datetime | None = None
    sources: set | None = None
    authors: set | None = None
    include_archived: bool = False


@dataclass
class Hit:
    """snippet marks matches with \x02 ... \x03; callers render them."""
    id: str
    title: str
    type: str
    snippet: str
    score: float
    created: str
    occurred: str | None
    author: str
    tags: list


def to_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    text = str(value)
    if len(text) == 10:  # date only: midnight JST
        return datetime.fromisoformat(text).replace(tzinfo=JST).timestamp()
    moment = datetime.fromisoformat(text)
    return (moment if moment.tzinfo else moment.replace(tzinfo=JST)).timestamp()


SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
  id TEXT PRIMARY KEY, type TEXT, title TEXT, tags TEXT, source TEXT, created TEXT, updated TEXT,
  occurred TEXT, author TEXT, private INTEGER, status TEXT, summary TEXT, date_ts REAL);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, entry_id TEXT, seq INTEGER, text TEXT, embedding_pending INTEGER);
CREATE INDEX IF NOT EXISTS chunks_entry ON chunks(entry_id);
CREATE INDEX IF NOT EXISTS chunks_pending ON chunks(embedding_pending);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, title, chunk_id UNINDEXED, tokenize='trigram');
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Index:
    def __init__(self, db_path, dim: int):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{dim}])")
        self.db.commit()

    # --- writing -------------------------------------------------------------
    def _drop_chunks(self, entry_id):
        rows = [r["id"] for r in self.db.execute("SELECT id FROM chunks WHERE entry_id=?", (entry_id,))]
        for chunk_id in rows:
            self.db.execute("DELETE FROM vec_chunks WHERE rowid=?", (chunk_id,))
            self.db.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk_id,))
        self.db.execute("DELETE FROM chunks WHERE entry_id=?", (entry_id,))

    def upsert(self, entry) -> None:
        date_ts = to_timestamp(entry.occurred) or to_timestamp(entry.created)
        searchable = "\n".join(filter(None, [entry.summary, entry.body]))
        texts = chunk(searchable) or [entry.title]
        with self.lock:
            # The vectors depend on the title and the chunk texts only. When neither changed (a private toggle,
            # tags, dates), keep the chunks: recomputing them would take the CPU for nothing.
            old = self.db.execute("SELECT title FROM entries WHERE id=?", (entry.id,)).fetchone()
            kept = [r["text"] for r in self.db.execute(
                "SELECT text FROM chunks WHERE entry_id=? ORDER BY seq", (entry.id,))]
            same = old is not None and old["title"] == entry.title and kept == texts
            if not same:
                self._drop_chunks(entry.id)
            self.db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (entry.id, entry.type, entry.title, json.dumps(entry.tags, ensure_ascii=False), entry.source,
                 entry.created, entry.updated, entry.occurred, entry.author, int(bool(entry.private)),
                 entry.status, entry.summary, date_ts))
            for seq, text in enumerate([] if same else texts):
                cursor = self.db.execute(
                    "INSERT INTO chunks(entry_id,seq,text,embedding_pending) VALUES (?,?,?,1)", (entry.id, seq, text))
                self.db.execute("INSERT INTO chunks_fts(text,title,chunk_id) VALUES (?,?,?)",
                                (text, entry.title if seq == 0 else "", cursor.lastrowid))
            self.db.commit()

    def remove_from_search(self, id) -> None:
        with self.lock:
            self._drop_chunks(id)
            self.db.execute("DELETE FROM entries WHERE id=?", (id,))
            self.db.commit()

    def pending(self, limit: int, *, newest: bool = False) -> list[tuple[int, str]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT c.id, e.title, c.text FROM chunks c JOIN entries e ON e.id=c.entry_id "
                f"WHERE c.embedding_pending=1 ORDER BY c.id {'DESC' if newest else 'ASC'} LIMIT ?", (limit,)).fetchall()
        return [(r["id"], f"{r['title']}\n{r['text']}") for r in rows]

    def store_vectors(self, rows: list[tuple[int, list[float]]]) -> None:
        with self.lock:
            for chunk_id, vector in rows:
                if not self.db.execute("SELECT 1 FROM chunks WHERE id=?", (chunk_id,)).fetchone():
                    continue  # rewritten meanwhile; its replacement is pending
                self.db.execute("DELETE FROM vec_chunks WHERE rowid=?", (chunk_id,))
                self.db.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?,?)",
                                (chunk_id, sqlite_vec.serialize_float32(vector)))
                self.db.execute("UPDATE chunks SET embedding_pending=0 WHERE id=?", (chunk_id,))
            self.db.commit()

    def requeue_all(self) -> None:
        with self.lock:
            self.db.execute("DELETE FROM vec_chunks")
            self.db.execute("UPDATE chunks SET embedding_pending=1")
            self.db.commit()

    def pending_count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT count(*) FROM chunks WHERE embedding_pending=1").fetchone()[0]

    def get_meta(self, key):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key, value):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))
            self.db.commit()

    def entry_count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT count(*) FROM entries WHERE status='active'").fetchone()[0]

    # --- reading -------------------------------------------------------------
    @staticmethod
    def _where(f: Filters):
        clauses, args = [], []
        if not f.include_archived:
            clauses.append("e.status='active'")
        if not f.include_private:
            clauses.append("e.private=0")
        for column, values in (("e.type", f.types), ("e.source", f.sources)):
            if values:
                clauses.append(f"{column} IN ({','.join('?' * len(values))})")
                args += list(values)
        if f.tags:
            clauses.append(f"EXISTS (SELECT 1 FROM json_each(e.tags) WHERE value IN ({','.join('?' * len(f.tags))}))")
            args += list(f.tags)
        if f.authors:
            clauses.append("(" + " OR ".join("e.author=? OR e.author LIKE ?" for _ in f.authors) + ")")
            for name in f.authors:
                args += [name, name + " (%"]
        if f.start:
            clauses.append("e.date_ts >= ?")
            args.append(f.start.timestamp())
        if f.end:
            clauses.append("e.date_ts < ?")
            args.append(f.end.timestamp())
        return (" AND ".join(clauses) or "1"), args

    @staticmethod
    def _hit(row, snippet, score) -> Hit:
        return Hit(row["id"], row["title"], row["type"], snippet, score, row["created"], row["occurred"],
                   row["author"], json.loads(row["tags"] or "[]"))

    def fts(self, query: str, *, filters: Filters, limit: int) -> list[Hit]:
        terms = [t for t in re.split(r"\s+", query.strip()) if t]
        if not terms:
            return []
        where, args = self._where(filters)
        with self.lock:
            if all(len(t) >= 3 for t in terms):
                match = " AND ".join('"' + t.replace('"', '""') + '"' for t in terms)
                rows = self.db.execute(
                    "SELECT e.*, snippet(chunks_fts, 0, char(2), char(3), '…', 24) AS snip, bm25(chunks_fts) AS rank "
                    "FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.chunk_id JOIN entries e ON e.id=c.entry_id "
                    f"WHERE chunks_fts MATCH ? AND {where} ORDER BY rank LIMIT ?",
                    [match, *args, limit * 5]).fetchall()
                scored = [(r, r["snip"], -r["rank"]) for r in rows]
            else:  # trigram cannot index 1-2 character terms
                like = " AND ".join("(c.text LIKE ? OR e.title LIKE ?)" for _ in terms)
                like_args = [v for t in terms for v in ("%" + t + "%",) * 2]
                rows = self.db.execute(
                    "SELECT e.*, c.text AS body FROM chunks c JOIN entries e ON e.id=c.entry_id "
                    f"WHERE {like} AND {where} ORDER BY e.date_ts DESC LIMIT ?",
                    [*like_args, *args, limit * 5]).fetchall()
                scored = [(r, _around(r["body"], terms[0]), 0.0) for r in rows]
        best = {}
        for row, snip, score in scored:
            if row["id"] not in best:
                best[row["id"]] = self._hit(row, snip, score)
        return list(best.values())[:limit]

    def knn(self, vector: list[float], *, filters: Filters, limit: int) -> list[Hit]:
        where, args = self._where(filters)
        with self.lock:
            near = self.db.execute(
                "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
                (sqlite_vec.serialize_float32(vector), limit * 5)).fetchall()
            hits, seen = [], set()
            for item in near:
                row = self.db.execute(
                    f"SELECT e.*, c.text AS body FROM chunks c JOIN entries e ON e.id=c.entry_id "
                    f"WHERE c.id=? AND {where}", [item["rowid"], *args]).fetchone()
                if row and row["id"] not in seen:
                    seen.add(row["id"])
                    hits.append(self._hit(row, row["body"][:160], -item["distance"]))
        return hits[:limit]

    def recent(self, filters: Filters, limit: int) -> list[Hit]:
        where, args = self._where(filters)
        with self.lock:
            rows = self.db.execute(
                "SELECT e.*, (SELECT text FROM chunks WHERE entry_id=e.id ORDER BY seq LIMIT 1) AS body "
                f"FROM entries e WHERE {where} ORDER BY e.date_ts DESC LIMIT ?", [*args, limit]).fetchall()
        return [self._hit(r, (r["body"] or "")[:160], 0.0) for r in rows]


def _around(text: str, term: str, width: int = 60) -> str:
    at = text.find(term)
    if at < 0:
        return text[:width * 2]
    start = max(0, at - width)
    return ("…" if start else "") + text[start:at] + "\x02" + term + "\x03" + text[at + len(term):at + len(term) + width]
