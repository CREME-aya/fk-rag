"""Files on disk: entries under repo/, images under assets/ named by content hash."""
import hashlib
import os
import re
import tempfile
from pathlib import Path

from app.model import Entry, InvalidInput, TooLarge, check_id

ASSET_RE = re.compile(r"^sha256:([0-9a-f]{64})$")
FOLDERS = {"memory": "memory", "document": "docs"}


def image_kind(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:4] == b"GIF8":
        return "gif"
    return None


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class Store:
    def __init__(self, settings):
        self.settings = settings
        self.repo = Path(settings.repo_dir)
        self.assets = Path(settings.assets_dir)

    def path_for(self, entry: Entry) -> Path:
        check_id(entry.id)
        if entry.type not in FOLDERS:
            raise InvalidInput("typeはmemoryかdocumentです")
        year, month = entry.created[:4], entry.created[5:7]
        if not (year.isdigit() and month.isdigit()):
            raise InvalidInput("createdの形式が正しくありません")
        return self.repo / FOLDERS[entry.type] / year / month / f"{entry.id}.md"

    def write(self, entry: Entry) -> Path:
        path = self.path_for(entry)
        atomic_write(path, entry.to_markdown().encode("utf-8"))
        return path

    def find(self, id: str) -> Path | None:
        check_id(id)
        for folder in FOLDERS.values():
            for path in (self.repo / folder).glob(f"*/*/{id}.md"):
                return path
        return None

    def read(self, id: str) -> Entry | None:
        path = self.find(id)
        return Entry.from_markdown(path.read_text("utf-8")) if path else None

    def save_asset(self, data: bytes) -> str:
        if len(data) > self.settings.max_image_bytes:
            raise TooLarge("画像は1枚20MBまでです")
        kind = image_kind(data)
        if kind is None:
            raise InvalidInput("対応している画像はPNG・JPEG・WebP・GIFです")
        digest = hashlib.sha256(data).hexdigest()
        path = self.assets / digest[:2] / digest[2:4] / f"{digest}.{kind}"
        if not path.exists():
            atomic_write(path, data)
        return "sha256:" + digest

    def asset_path(self, ref: str) -> Path:
        match = ASSET_RE.fullmatch(ref or "")
        if not match:
            raise InvalidInput("画像の参照が正しくありません")
        digest = match.group(1)
        for path in (self.assets / digest[:2] / digest[2:4]).glob(f"{digest}.*"):
            return path
        raise InvalidInput("画像が見つかりません")
