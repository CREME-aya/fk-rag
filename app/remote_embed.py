"""subPC embedding server: texts in, normalized passage vectors out. Holds no state; notePC stores the results.

Runs on the subPC (GPU when available). The notePC embedder reaches it through subpc-control's rag socket.
"""
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException

log = logging.getLogger("rag.remote_embed")
MAX_TEXTS = 32
MAX_CHARS = 4000


def create_app(embedder=None, *, device: str = "cpu", model: str | None = None) -> FastAPI:
    state = {"embedder": embedder, "device": device, "model": model or getattr(embedder, "model_name", ""),
             "last_used": time.monotonic()}
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.embed = state

    @app.get("/health")
    def health():
        return {"model_loaded": state["embedder"] is not None, "model": state["model"], "device": state["device"]}

    @app.post("/embed")
    def embed(payload: dict = Body(...)):
        texts = payload.get("texts")
        if not isinstance(texts, list) or not texts or len(texts) > MAX_TEXTS:
            raise HTTPException(422, f"texts は1〜{MAX_TEXTS}件の配列で指定してください")
        if state["embedder"] is None:
            raise HTTPException(503, "モデルを読み込み中です")
        vectors = state["embedder"].passages([str(t)[:MAX_CHARS] for t in texts])
        state["last_used"] = time.monotonic()
        return {"vectors": vectors, "model": state["model"], "device": state["device"]}

    return app


def idle_expired(*, last_used: float, now: float, limit: float) -> bool:
    """The container exits by itself when unused, so a lost notePC can never keep the subPC awake."""
    return limit > 0 and now - last_used > limit


def providers_for(device: str) -> list[str]:
    import onnxruntime
    available = onnxruntime.get_available_providers()
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        raise RuntimeError("CUDA が使えません: " + ", ".join(available))
    return ["CPUExecutionProvider"]


def main():
    import uvicorn

    from app.embedder import Embedder

    logging.basicConfig(level=logging.INFO)
    model = os.getenv("RAG_EMBED_MODEL", "intfloat/multilingual-e5-base")
    threads = int(os.getenv("RAG_EMBED_THREADS", str(os.cpu_count() or 4)))
    app = create_app(device="loading", model=model)

    def load():
        try:
            embedder = Embedder.load(model, Path("/models"), threads=threads,
                                     providers=providers_for(os.getenv("RAG_EMBED_DEVICE", "auto")))
        except Exception:
            log.exception("モデルを読み込めません")
            app.state.embed.update(device="error")
            return
        app.state.embed.update(embedder=embedder, device=embedder.device)
        log.info("モデルを読み込みました: %s (%s)", model, embedder.device)

    threading.Thread(target=load, daemon=True).start()
    limit = float(os.getenv("RAG_REMOTE_IDLE_EXIT", "900"))

    def watch_idle():
        while not idle_expired(last_used=app.state.embed["last_used"], now=time.monotonic(), limit=limit):
            time.sleep(30)
        log.info("%d秒使われなかったため終了します", limit)
        os._exit(0)

    threading.Thread(target=watch_idle, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("RAG_REMOTE_PORT", "8099")), log_level="warning")


if __name__ == "__main__":
    main()
