"""Who did what, when. Searches record the query and returned ids, never bodies. Kept one year."""
import json
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

RETENTION = timedelta(days=365)


class OpLog:
    def __init__(self, db_path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS ops (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, client TEXT, "
            "model TEXT, action TEXT, targets TEXT, summary TEXT, git_commit TEXT)")
        self.db.execute("CREATE INDEX IF NOT EXISTS ops_at ON ops(at)")
        self.db.commit()

    def record(self, client, model, action, target_ids, summary, commit=None, *, at: datetime):
        with self.lock:
            self.db.execute("INSERT INTO ops(at,client,model,action,targets,summary,git_commit) VALUES (?,?,?,?,?,?,?)",
                            (at.isoformat(), client, model, action, json.dumps(list(target_ids)), summary[:300], commit))
            self.db.commit()

    def query(self, *, client=None, action=None, target=None, start=None, end=None, limit=100) -> list[dict]:
        clauses, args = [], []
        for column, value in (("client", client), ("action", action)):
            if value:
                clauses.append(f"{column}=?")
                args.append(value)
        if target:
            clauses.append("targets LIKE ?")
            args.append(f'%"{target}"%')
        if start:
            clauses.append("at >= ?")
            args.append(start.isoformat())
        if end:
            clauses.append("at < ?")
            args.append(end.isoformat())
        where = " AND ".join(clauses) or "1"
        with self.lock:
            rows = self.db.execute(f"SELECT * FROM ops WHERE {where} ORDER BY id DESC LIMIT ?", [*args, limit]).fetchall()
        return [dict(r, targets=json.loads(r["targets"])) for r in rows]

    def prune(self, now: datetime) -> int:
        with self.lock:
            cursor = self.db.execute("DELETE FROM ops WHERE at < ?", ((now - RETENTION).isoformat(),))
            self.db.commit()
            return cursor.rowcount
