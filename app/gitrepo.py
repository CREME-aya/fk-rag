"""The repo is the source of truth. Writes are committed in batches, one commit per author."""
import subprocess
import threading
import time
from pathlib import Path


class GitRepo:
    def __init__(self, repo_dir, *, interval: int, batch: int, clock=time.monotonic):
        self.repo_dir = Path(repo_dir)
        self.interval, self.batch, self.clock = interval, batch, clock
        self.lock = threading.Lock()
        self.pending: dict[str, dict] = {}  # author -> {"paths": set, "actions": {action: n}, "since": t}

    def git(self, *args, author: str | None = None) -> str:
        env = None
        if author:
            email = author.split(" ")[0] + "@rag.local"
            env = {"GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": email,
                   "GIT_COMMITTER_NAME": "fk-rag", "GIT_COMMITTER_EMAIL": "rag@rag.local",
                   "HOME": "/tmp", "PATH": "/usr/bin:/bin:/usr/local/bin"}
        result = subprocess.run(["git", "-C", str(self.repo_dir), *args], capture_output=True, text=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip()[:300]}")
        return result.stdout

    def ensure(self):
        if (self.repo_dir / ".git").exists():
            return
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")
        (self.repo_dir / ".gitattributes").write_text("*.md text eol=lf\n")
        self.git("add", ".gitattributes")
        self.git("commit", "-q", "-m", "RAGリポジトリを作成", author="fk-rag (system)")

    def record(self, path: Path, author: str, action: str):
        with self.lock:
            item = self.pending.setdefault(author, {"paths": set(), "actions": {}, "since": self.clock()})
            item["paths"].add(Path(path))
            item["actions"][action] = item["actions"].get(action, 0) + 1

    def _commit(self, author, item) -> str | None:
        paths = [str(p.relative_to(self.repo_dir)) for p in item["paths"]]
        self.git("add", "-A", "--", *paths)
        if not self.git("diff", "--cached", "--name-only").strip():
            return None
        message = "、".join(f"{action} {n}件" for action, n in item["actions"].items())
        self.git("commit", "-q", "-m", message, author=author)
        return self.git("rev-parse", "HEAD").strip()

    def _flush(self, due) -> list[str]:
        commits = []
        with self.lock:
            for author in [a for a, item in self.pending.items() if due(item)]:
                commit = self._commit(author, self.pending.pop(author))
                if commit:
                    commits.append(commit)
        return commits

    def flush_due(self) -> list[str]:
        now = self.clock()
        return self._flush(lambda item: now - item["since"] >= self.interval
                           or sum(item["actions"].values()) >= self.batch)

    def flush_all(self) -> list[str]:
        return self._flush(lambda item: True)

    def head(self) -> str:
        return self.git("rev-parse", "HEAD").strip()
