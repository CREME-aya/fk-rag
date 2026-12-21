"""MCP tools for LLMs. Each call authenticates from the HTTP request that carried it."""
from dataclasses import asdict, replace

import anyio
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from app.auth import clean_model
from app.model import InvalidInput, TooLarge


def _hit(h):
    from app.api import hit_dict
    return hit_dict(h)
from app.service import Conflict, NotFound, RateLimited

WRITE_GUIDE = ("題名・タグ・出来事の日（occurred、YYYY-MM-DD、分かる時だけ）を必ず考えて付けること。"
               "文書（document）には日本語の要約（summary、1〜3文）を付けること。英語の資料も原文のまま保存する。"
               "画像には説明文（caption）が必須。")
MODEL_ARG = " modelには今このやり取りで使っているあなた自身のモデルID（例: claude-opus-5-5）を毎回入れること。編集者として記録される。"


def build_mcp(service, auth, decode_images) -> FastMCP:
    mcp = FastMCP("fk-rag", stateless_http=True, json_response=True, streamable_http_path="/mcp",
                  transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    def actor(ctx: Context, model: str | None = None):
        """The model given as a tool argument (the one actually in use) wins over the X-RAG-Model header."""
        request = ctx.request_context.request
        host = request.client.host if request.client else ""
        who = auth.actor(request.headers.get("authorization"), request.headers.get("x-rag-model"), host)
        return replace(who, model=clean_model(model)) if model and model.strip() else who

    async def call(fn, *args, **kwargs):
        try:
            return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
        except (Conflict, NotFound, RateLimited, InvalidInput, TooLarge) as error:
            raise ValueError(f"{type(error).__name__}: {error}") from None

    @mcp.tool(description="記憶・資料を検索する。queryには「先週の〇〇」のような相対的な日付も使える（基準はサーバーの現在時刻）。"
              "絞り込み：type、tags、source（入手元）、author（書き込んだクライアント名）、"
              "start/end（YYYY-MM-DD、両端を含む。出来事の日、なければ作成日）。")
    async def search(query: str, ctx: Context, type: str | None = None, tags: list[str] | None = None, limit: int = 10,
                     source: str | None = None, author: str | None = None, start: str | None = None,
                     end: str | None = None) -> dict:
        result = await call(service.search, actor(ctx), query, types=[type] if type else None, tags=tags, limit=limit,
                            sources=[source] if source else None, authors=[author] if author else None,
                            start=start, end=end)
        return {"hits": [_hit(h) for h in result.hits], "semantic": result.semantic,
                "range": [t.isoformat() for t in result.range] if result.range else None}

    @mcp.tool(description="IDで記事全体（本文と項目）を取得する。更新するときは返ったupdatedをexpected_updatedに使う。")
    async def get(id: str, ctx: Context) -> dict:
        return asdict(await call(service.get, actor(ctx), id))

    @mcp.tool(description="新しい記憶(memory)または資料(document)を書き込む。" + WRITE_GUIDE +
              " ほぼ同じ記憶が既にあると作成せずduplicate_ofを返すので、その記事をupdateすること。" + MODEL_ARG)
    async def create(type: str, title: str, body: str, ctx: Context, tags: list[str] | None = None,
                     source: str | None = None, occurred: str | None = None, summary: str | None = None,
                     private: bool = False, images: list[dict] | None = None, model: str | None = None) -> dict:
        return await call(service.create, actor(ctx, model), type=type, title=title, body=body, tags=tags or (),
                          source=source, occurred=occurred, summary=summary, private=private,
                          images=decode_images(images))

    @mcp.tool(description="記事を書き換える。getで得たupdatedをexpected_updatedに渡す（他で更新済みならConflict）。" + WRITE_GUIDE + MODEL_ARG)
    async def update(id: str, expected_updated: str, ctx: Context, title: str | None = None, body: str | None = None,
                     tags: list[str] | None = None, source: str | None = None, occurred: str | None = None,
                     summary: str | None = None, private: bool | None = None, model: str | None = None) -> dict:
        fields = {k: v for k, v in dict(title=title, body=body, tags=tags, source=source, occurred=occurred,
                                        summary=summary, private=private).items() if v is not None}
        return await call(service.update, actor(ctx, model), id, expected_updated=expected_updated, **fields)

    @mcp.tool(description="不要になった記事をアーカイブする（検索から外れる。理由を書くこと）。" + MODEL_ARG)
    async def archive(id: str, reason: str, ctx: Context, model: str | None = None) -> dict:
        return await call(service.archive, actor(ctx, model), id, reason)

    @mcp.tool(description="最近の記事の一覧。")
    async def list_recent(ctx: Context, limit: int = 20) -> list[dict]:
        return [_hit(h) for h in await call(service.recent, actor(ctx), limit)]

    @mcp.tool(description="件数・ベクトル化待ち・容量の状態。")
    async def status(ctx: Context) -> dict:
        actor(ctx)
        return await call(service.status)

    return mcp
