"""embedder service: turns pending chunks into vectors on the CPU, and embeds search queries.

Runs one ONNX export of the configured model (onnxruntime), so the same file can later run on a GPU.
e5 models expect "passage: " for documents and "query: " for questions.
"""
import contextlib
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("rag.embedder")
MAX_TOKENS = 512


def onnx_repo(model_name: str) -> str:
    return os.getenv("RAG_EMBED_ONNX_REPO") or "Xenova/" + model_name.split("/")[-1]


class Embedder:
    def __init__(self, encode_raw, *, model_name: str):
        self.encode_raw, self.model_name = encode_raw, model_name

    @classmethod
    def load(cls, model_name: str, cache_dir, *, threads: int = 2, providers: list[str] | None = None) -> "Embedder":
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        repo = onnx_repo(model_name)
        model_file = os.getenv("RAG_EMBED_ONNX_FILE", "onnx/model.onnx")
        tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", cache_dir=cache_dir))
        tokenizer.enable_truncation(MAX_TOKENS)
        tokenizer.enable_padding()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(hf_hub_download(repo, model_file, cache_dir=cache_dir), options,
                                               providers=providers or ["CPUExecutionProvider"])
        names = {i.name for i in session.get_inputs()}

        def encode_raw(texts):
            batch = tokenizer.encode_batch(list(texts))
            ids = np.array([b.ids for b in batch], dtype=np.int64)
            mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = session.run(None, feeds)[0]
            weights = mask[..., None].astype(np.float32)
            return (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)

        embedder = cls(encode_raw, model_name=model_name)
        embedder.device = "cuda" if session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        return embedder

    def _normalized(self, texts):
        vectors = np.asarray(self.encode_raw(texts), dtype=np.float32)
        vectors /= np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
        return [v.tolist() for v in vectors]

    def passages(self, texts):
        return self._normalized(["passage: " + t for t in texts])

    def query(self, text):
        return self._normalized(["query: " + text])[0]


def sync_model(index, model_name: str):
    """Vectors from a different model are not comparable: rebuild them all."""
    if index.get_meta("embed_model") != model_name:
        if index.get_meta("embed_model") is not None:
            log.warning("埋め込みモデルが変わったため、全文書をベクトル化し直します")
        index.requeue_all()
        index.set_meta("embed_model", model_name)


class Worker:
    """The main loop (run) hands batches to the subPC while offloading, or computes them here.

    While the subPC works or wakes up, a second loop (assist) keeps the notePC CPU busy too. The main loop takes
    the queue from the front and assist from the back; `claimed` keeps them off the same chunk.
    """

    def __init__(self, index, embedder, *, batch: int = 16, assist_batch: int = 8, idle_sleep: float = 5,
                 stats=None, offloader=None):
        self.index, self.embedder, self.batch, self.idle_sleep = index, embedder, batch, idle_sleep
        self.assist_batch = assist_batch  # small: the end of the queue should not wait long for the slower CPU
        self.stats, self.offloader = stats, offloader
        self.claimed: set[int] = set()
        self.claim_lock = threading.Lock()
        self.cpu_lock = threading.Lock()  # one batch at a time on this CPU, also when offloading ends mid-batch

    @contextlib.contextmanager
    def _claim(self, limit: int, *, newest: bool = False):
        with self.claim_lock:
            found = self.index.pending(limit + len(self.claimed), newest=newest)
            rows = [row for row in found if row[0] not in self.claimed][:limit]
            ids = {chunk_id for chunk_id, _ in rows}
            self.claimed |= ids
            if not rows and not self.claimed and self.stats is not None:
                self.stats.finish()
        try:
            yield rows
        finally:
            with self.claim_lock:
                self.claimed -= ids

    def _local(self, texts):
        with self.cpu_lock:
            return self.embedder.passages(texts)

    def _store(self, rows, vectors, place: str):
        self.index.store_vectors([(chunk_id, vector) for (chunk_id, _), vector in zip(rows, vectors)])
        if self.stats is not None:
            self.stats.record(len(rows), place)

    def run_once(self) -> int:
        if self.offloader is not None:
            self.offloader.tick(self.index.pending_count())
        with self._claim(self.batch) as rows:
            if not rows:
                return 0
            if self.stats is not None:
                self.stats.begin()
            texts = [text for _, text in rows]
            vectors, place = None, "cpu"
            if self.offloader is not None and self.offloader.active:
                from app.offload import OffloadError
                try:
                    vectors = self.offloader.passages(texts)
                    place = self.stats.mode if self.stats is not None else "subpc"
                except OffloadError as error:
                    self.offloader.fail(error)
            if vectors is None:
                vectors = self._local(texts)
            self._store(rows, vectors, place)
            return len(rows)

    def assist_once(self) -> int:
        """One batch on the notePC CPU next to the subPC; nothing when the main loop already uses this CPU."""
        if self.offloader is None or not (self.offloader.active or self.offloader.starting):
            return 0
        with self._claim(self.assist_batch, newest=True) as rows:
            if not rows:
                return 0
            if self.stats is not None:
                self.stats.begin()
            self._store(rows, self._local([text for _, text in rows]), "cpu")
            return len(rows)

    def run(self, stop: threading.Event):
        if self.offloader is not None:
            threading.Thread(target=self._loop, args=(self.assist_once, min(1, self.idle_sleep), stop), daemon=True).start()
        self._loop(self.run_once, self.idle_sleep, stop)

    def _loop(self, step, idle: float, stop: threading.Event):
        while not stop.is_set():
            try:
                if not step():
                    stop.wait(idle)
            except Exception:
                log.exception("ベクトル化に失敗しました。少し待って再試行します")
                stop.wait(30)


def main():
    import uvicorn
    from fastapi import Body, FastAPI

    from app.config import load_settings
    from app.embed_stats import EmbedStats
    from app.index import Index

    logging.basicConfig(level=logging.INFO)
    os.nice(10)  # shares the CPU with game servers
    settings = load_settings()
    state = {"embedder": None}
    stats = EmbedStats()
    index = Index(settings.index_db, settings.embed_dim)
    app = FastAPI(docs_url=None, redoc_url=None)

    @app.get("/health")
    def health():
        return {"model_loaded": state["embedder"] is not None, "model": settings.embed_model,
                "pending": index.pending_count(), "stats": stats.snapshot(index.pending_count())}

    @app.post("/embed")
    def embed(payload: dict = Body(...)):
        from fastapi import HTTPException
        if state["embedder"] is None:
            raise HTTPException(503, "モデルを読み込み中です")
        text = str(payload.get("text", ""))[:4000]
        return {"vector": state["embedder"].query(text), "model": settings.embed_model}

    def start():
        started = time.monotonic()
        state["embedder"] = Embedder.load(settings.embed_model, Path("/models"), threads=settings.embed_threads)
        log.info("モデルを読み込みました: %s (%.0f秒)", settings.embed_model, time.monotonic() - started)
        sync_model(index, settings.embed_model)
        offloader = None
        if settings.offload_socket:
            from app.offload import Offloader, RagSocketClient
            socket_path = Path(settings.offload_socket)
            offloader = Offloader(RagSocketClient(str(socket_path)), stats, model=settings.embed_model,
                                  threshold=settings.offload_threshold, available=socket_path.exists)
        Worker(Index(settings.index_db, settings.embed_dim), state["embedder"], stats=stats,
               offloader=offloader).run(threading.Event())

    threading.Thread(target=start, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=8097, log_level="warning")


if __name__ == "__main__":
    main()
