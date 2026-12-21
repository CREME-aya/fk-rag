"""api service: HTTP + MCP. The only process that writes the repo."""
import asyncio
import base64
import binascii
import contextlib
import logging
from dataclasses import asdict
from datetime import datetime

import httpx
from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from app.auth import Auth
from app.config import Client, load_clients, load_settings
from app.mcp_tools import build_mcp
from app.model import InvalidInput, TooLarge
from app.history import entry_history
from app.store import ASSET_RE, image_kind
from app.service import JST, Actor, Conflict, NotFound, RateLimited, build_service

log = logging.getLogger("rag.api")
ERRORS = {Conflict: 409, NotFound: 404, RateLimited: 429, InvalidInput: 400, TooLarge: 413}
WEB = Actor(Client("web", "", False), "human")


def decode_images(items) -> list[tuple[bytes, str]]:
    result = []
    for item in items or []:
        try:
            result.append((base64.b64decode(item["data_base64"], validate=True), item.get("caption", "")))
        except (KeyError, TypeError, binascii.Error):
            raise InvalidInput("imagesは{data_base64, caption}の一覧です") from None
    return result


def hit_dict(hit) -> dict:
    value = asdict(hit)
    value["snippet"] = value["snippet"].replace("\x02", "«").replace("\x03", "»")
    return value


def remote_embedder(url):
    def embed(text):
        response = httpx.post(f"{url}/embed", json={"text": text}, timeout=2)
        response.raise_for_status()
        return response.json()["vector"]
    return embed


def embedder_health(url):
    """The embedder's own view (mode, rate, ETA) for the status display; None when it cannot be reached."""
    try:
        response = httpx.get(f"{url}/health", timeout=2)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def create_app(settings, clients, service) -> FastAPI:
    auth = Auth(clients)
    mcp = build_mcp(service, auth, decode_images)

    async def every(seconds, fn):
        while True:
            await asyncio.sleep(seconds)
            try:
                await asyncio.to_thread(fn)
            except Exception:
                log.exception("定期処理に失敗しました")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        service.oplog.prune(datetime.now(JST))
        tasks = [asyncio.create_task(every(30, service.git.flush_due)),
                 asyncio.create_task(every(86400, lambda: service.oplog.prune(datetime.now(JST))))]
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.to_thread(service.git.flush_all)

    app = FastAPI(title="fk-rag", lifespan=lifespan, docs_url=None, redoc_url=None)

    for error_type, code in ERRORS.items():
        app.add_exception_handler(error_type, lambda request, error, code=code: JSONResponse(
            {"error": str(error)}, status_code=code))

    def current(request: Request) -> Actor:
        host = request.client.host if request.client else ""
        return auth.actor(request.headers.get("authorization"), request.headers.get("x-rag-model"), host)

    @app.middleware("http")
    async def guard_mcp(request: Request, call_next):
        if request.url.path.startswith("/mcp"):
            try:
                current(request)
            except HTTPException as error:
                return JSONResponse({"error": error.detail}, status_code=error.status_code)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/v1/entries", status_code=201)
    def create(payload: dict = Body(...), actor: Actor = Depends(current)):
        fields = {k: payload.get(k) for k in ("type", "title", "body", "source", "occurred", "summary")}
        result = service.create(actor, **fields, tags=payload.get("tags") or (), private=bool(payload.get("private")),
                                images=decode_images(payload.get("images")))
        if result["duplicate_of"]:
            return JSONResponse(result, status_code=200)
        return result

    @app.patch("/v1/entries/{id}")
    def update(id: str, payload: dict = Body(...), actor: Actor = Depends(current)):
        payload = dict(payload)
        expected = payload.pop("expected_updated", None)
        if not expected:
            raise InvalidInput("expected_updatedが必要です")
        return service.update(actor, id, expected_updated=expected, **payload)

    @app.post("/v1/entries/{id}/archive")
    def archive(id: str, payload: dict = Body(...), actor: Actor = Depends(current)):
        return service.archive(actor, id, str(payload.get("reason") or ""))

    @app.get("/v1/entries/{id}")
    def get(id: str, actor: Actor = Depends(current)):
        return asdict(service.get(actor, id))

    @app.post("/v1/entries/{id}/private")
    def private_toggle(id: str, payload: dict = Body(...), actor: Actor = Depends(current)):
        if actor.client.external:
            raise HTTPException(403, "外部クライアントは公開範囲を変更できません")
        return service.set_private(actor, id, bool(payload.get("private")))

    @app.get("/v1/entries/{id}/history")
    def history(id: str, actor: Actor = Depends(current)):
        service.get(actor, id)
        return entry_history(settings.repo_dir, service.store.find(id))

    def filter_args(source, author, start, end, archived, source_prefix=None, model=None):
        return dict(sources=source, authors=author, start=start, end=end, archived=archived,
                    source_prefixes=source_prefix, models=model)

    @app.get("/v1/search")
    def search(q: str = "", type: str | None = None, tag: list[str] | None = Query(None), limit: int = 10,
               source: list[str] | None = Query(None), author: list[str] | None = Query(None),
               start: str | None = Query(None, alias="from"), end: str | None = Query(None, alias="to"),
               archived: bool = False, source_prefix: list[str] | None = Query(None),
               model: list[str] | None = Query(None), actor: Actor = Depends(current)):
        result = service.search(actor, q, types=[type] if type else None, tags=tag, limit=limit,
                                **filter_args(source, author, start, end, archived, source_prefix, model))
        return {"hits": [hit_dict(h) for h in result.hits], "semantic": result.semantic,
                "range": [t.isoformat() for t in result.range] if result.range else None}

    @app.get("/v1/entries")
    def entries(type: str | None = None, tag: list[str] | None = Query(None), limit: int = 50, offset: int = 0,
                order: str = "new", source: list[str] | None = Query(None), author: list[str] | None = Query(None),
                start: str | None = Query(None, alias="from"), end: str | None = Query(None, alias="to"),
                archived: bool = False, source_prefix: list[str] | None = Query(None),
                model: list[str] | None = Query(None), actor: Actor = Depends(current)):
        page = service.browse(actor, types=[type] if type else None, tags=tag, limit=limit, offset=offset,
                              order=order, **filter_args(source, author, start, end, archived, source_prefix, model))
        return {"hits": [hit_dict(h) for h in page["hits"]], "total": page["total"]}

    @app.get("/v1/facets")
    def facets(type: str | None = None, tag: list[str] | None = Query(None), source: list[str] | None = Query(None),
               author: list[str] | None = Query(None), start: str | None = Query(None, alias="from"),
               end: str | None = Query(None, alias="to"), archived: bool = False,
               source_prefix: list[str] | None = Query(None), model: list[str] | None = Query(None),
               actor: Actor = Depends(current)):
        return service.facets(actor, types=[type] if type else None, tags=tag,
                              **filter_args(source, author, start, end, archived, source_prefix, model))

    @app.get("/v1/recent")
    def recent(limit: int = 20, actor: Actor = Depends(current)):
        return [hit_dict(h) for h in service.recent(actor, limit)]

    @app.get("/v1/assets/{ref}")
    def asset(ref: str, actor: Actor = Depends(current)):
        if not ASSET_RE.fullmatch(ref):
            raise InvalidInput("画像の参照が正しくありません")
        try:
            path = service.store.asset_path(ref)
        except InvalidInput:
            raise NotFound("画像がありません") from None
        media = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}
        return FileResponse(path, media_type=media[image_kind(path.read_bytes()[:16])])

    @app.get("/v1/status")
    def status(actor: Actor = Depends(current)):
        return {**service.status(), "embedder": embedder_health(settings.embedder_url)}

    @app.post("/internal/entries/{id}/private")
    def private(id: str, request: Request, payload: dict = Body(...)):
        token = request.headers.get("x-internal-token", "")
        if not settings.internal_token or token != settings.internal_token:
            raise HTTPException(401, "内部トークンが正しくありません")
        return service.set_private(WEB, id, bool(payload.get("private")))

    app.mount("/", mcp.streamable_http_app())
    return app


def __getattr__(name):
    if name == "app":
        settings = load_settings()
        service = build_service(settings, embed=remote_embedder(settings.embedder_url))
        globals()["app"] = create_app(settings, load_clients(settings.clients_file), service)
        return globals()["app"]
    raise AttributeError(name)
