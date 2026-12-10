"""web service: the human search screen. Reads the index and repo; the only write is the private toggle (via api)."""
import html
import re
import subprocess
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import markdown
import nh3
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from app.config import load_settings
from app.index import JST, Filters, Index
from app.model import InvalidInput
from app.oplog import OpLog
from app.search import Searcher
from app.service import dir_bytes
from app.store import Store, image_kind

HERE = Path(__file__).parent
PERIODS = [("today", "今日"), ("week", "今週"), ("month", "今月")]
ACTIONS = ["create", "update", "archive", "search", "private", "public"]


def highlight(snippet: str) -> Markup:
    escaped = html.escape(snippet or "")
    return Markup(escaped.replace("\x02", "<mark>").replace("\x03", "</mark>"))


def period_range(key, now):
    today = now.astimezone(JST).replace(hour=0, minute=0, second=0, microsecond=0)
    if key == "today":
        return today, today + timedelta(days=1)
    if key == "week":
        start = today - timedelta(days=today.weekday())
        return start, start + timedelta(days=7)
    if key == "month":
        start = today.replace(day=1)
        return start, (start + timedelta(days=32)).replace(day=1)
    return None


def render_body(body: str) -> str:
    body = re.sub(r"\]\((sha256:[0-9a-f]{64})\)", r"](/asset/\1)", body)
    rendered = markdown.markdown(body, extensions=["fenced_code", "tables"])
    return nh3.clean(rendered, url_schemes={"http", "https"}, link_rel="noopener noreferrer")


def create_web(settings, *, embed, set_private) -> FastAPI:
    index = Index(settings.index_db, settings.embed_dim)
    oplog, store, searcher = OpLog(settings.ops_db), Store(settings), Searcher(index, embed)
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["highlight"] = highlight
    usage_cache = {"at": 0.0, "value": 0}
    app = FastAPI(docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    def page(request, name, **context):
        return templates.TemplateResponse(request, name, context)

    @app.get("/", response_class=HTMLResponse)
    def search(request: Request, q: str = "", period: str = "", start: str = "", end: str = "", type: str = "",
               tag: str = "", source: str = "", author: str = ""):
        now = datetime.now(JST)
        filters = Filters(include_private=True, types={type} if type in ("memory", "document") else None,
                          tags={tag.strip().lower()} if tag.strip() else None,
                          sources={source.strip()} if source.strip() else None,
                          authors={author.strip()} if author.strip() else None)
        span = period_range(period, now)
        try:
            if start or end:
                span = (datetime.fromisoformat(start).replace(tzinfo=JST) if start else None,
                        datetime.fromisoformat(end).replace(tzinfo=JST) + timedelta(days=1) if end else None)
        except ValueError:
            span = None
        if span:
            filters.start, filters.end = span
        result = None
        if q.strip() or span or type or tag or source or author:
            result = searcher.search(q, filters=filters, limit=50, now=now)
            if span and not result.range:
                result.range = span if all(span) else None
        return page(request, "search.html", nav="search", q=q, period=period, periods=PERIODS, start=start, end=end,
                    type=type, tag=tag, source=source, author=author, result=result)

    def history(entry_path: Path):
        relative = entry_path.relative_to(settings.repo_dir)
        try:
            out = subprocess.run(["git", "-C", str(settings.repo_dir), "log", "--follow", "-p", "--format=%x01%aI%x00%an%x00%s",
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

    @app.get("/e/{id}", response_class=HTMLResponse)
    def entry(request: Request, id: str):
        try:
            path = store.find(id)
        except InvalidInput:
            raise HTTPException(400, "IDが正しくありません")
        if path is None:
            raise HTTPException(404, "記事が見つかりません")
        found = store.read(id)
        return page(request, "entry.html", nav="search", entry=found, body_html=render_body(found.body),
                    history=history(path))

    @app.post("/e/{id}/private")
    def toggle(request: Request, id: str, private: str = Form(...)):
        site = request.headers.get("sec-fetch-site")
        if site and site not in ("same-origin", "none"):
            raise HTTPException(403, "画面のボタンから操作してください")
        try:
            set_private(id, private == "1")
        except InvalidInput:
            raise HTTPException(400, "IDが正しくありません")
        return RedirectResponse(f"/e/{id}", status_code=303)

    @app.get("/log", response_class=HTMLResponse)
    def log(request: Request, client: str = "", action: str = ""):
        rows = oplog.query(client=client.strip() or None, action=action if action in ACTIONS else None, limit=300)
        return page(request, "log.html", nav="log", rows=rows, client=client, action=action, actions=ACTIONS)

    @app.get("/status", response_class=HTMLResponse)
    def status(request: Request):
        if time.monotonic() - usage_cache["at"] > 300:
            usage_cache.update(at=time.monotonic(), value=dir_bytes(settings.repo_dir, settings.assets_dir))
        used = usage_cache["value"]
        try:
            health = httpx.get(f"{settings.embedder_url}/health", timeout=1).json()
            embedder = "稼働中" if health.get("model_loaded") else "モデル読み込み中"
        except (httpx.HTTPError, ValueError):
            embedder = "停止中"
        return page(request, "status.html", nav="status", entries=index.entry_count(), pending=index.pending_count(),
                    used=used, warn=used >= settings.warn_bytes, blocked=used >= settings.image_limit_bytes,
                    embedder=embedder)

    @app.get("/asset/{ref:path}")
    def asset(ref: str):
        try:
            path = store.asset_path(ref)
        except InvalidInput:
            raise HTTPException(400, "画像の参照が正しくありません")
        kind = image_kind(path.read_bytes()[:16])
        media = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}[kind]
        return FileResponse(path, media_type=media)

    return app


def _remote(settings):
    def embed(text):
        response = httpx.post(f"{settings.embedder_url}/embed", json={"text": text}, timeout=2)
        response.raise_for_status()
        return response.json()["vector"]

    def set_private(id, value):
        response = httpx.post(f"{settings.api_url}/internal/entries/{id}/private", json={"private": value},
                              headers={"X-Internal-Token": settings.internal_token}, timeout=10)
        if response.status_code == 400:
            raise InvalidInput(response.json().get("error", ""))
        response.raise_for_status()

    return embed, set_private


def __getattr__(name):
    if name == "app":
        settings = load_settings()
        embed, set_private = _remote(settings)
        globals()["app"] = create_web(settings, embed=embed, set_private=set_private)
        return globals()["app"]
    raise AttributeError(name)
