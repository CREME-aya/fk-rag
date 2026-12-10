"""Per-entry change history from git (shared by the web UI and the API)."""
import subprocess
from pathlib import Path


def entry_history(repo_dir: Path, entry_path: Path) -> list[dict]:
    relative = entry_path.relative_to(repo_dir)
    try:
        out = subprocess.run(["git", "-C", str(repo_dir), "log", "--follow", "-p", "--format=%x01%aI%x00%an%x00%s",
                              "--", str(relative)], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    items = []
    for block in out.split("\x01")[1:]:
        head, _, diff = block.partition("\n")
        when, author, subject = (head.split("\x00") + ["", "", ""])[:3]
        lines = [l for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        items.append({"date": when[:16].replace("T", " "), "author": author, "subject": subject,
                      "diff": "\n".join(lines)})
    return items
