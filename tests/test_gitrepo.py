import subprocess

from app.gitrepo import GitRepo


def log(repo, fmt):
    return subprocess.run(["git", "-C", str(repo), "log", f"--format={fmt}"], capture_output=True, text=True).stdout.split()


def make(tmp_path, now):
    repo = GitRepo(tmp_path / "repo", interval=300, batch=50, clock=lambda: now[0])
    repo.ensure()
    return repo


def touch(repo, name):
    path = repo.repo_dir / name
    path.write_text(name)
    return path


def test_commits_after_interval_or_batch(tmp_path):
    now = [0]
    repo = make(tmp_path, now)
    repo.record(touch(repo, "a.md"), "mainpc-local (qwen)", "create")
    now[0] = 299
    assert repo.flush_due() == []
    now[0] = 300
    assert len(repo.flush_due()) == 1
    for i in range(50):
        repo.record(touch(repo, f"b{i}.md"), "mainpc-local (qwen)", "create")
    assert len(repo.flush_due()) == 1


def test_authors_are_separate_commits(tmp_path):
    now = [0]
    repo = make(tmp_path, now)
    repo.record(touch(repo, "a.md"), "mainpc-local (qwen)", "create")
    repo.record(touch(repo, "b.md"), "claude (opus)", "update")
    repo.flush_all()
    authors = subprocess.run(["git", "-C", str(repo.repo_dir), "log", "--format=%an"], capture_output=True, text=True).stdout
    assert "mainpc-local (qwen)" in authors and "claude (opus)" in authors
    assert len(authors.strip().splitlines()) == 3  # initial + 2


def test_nothing_to_commit_is_noop(tmp_path):
    now = [1000]
    repo = make(tmp_path, now)
    assert repo.flush_due() == [] and repo.flush_all() == []
