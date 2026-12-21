# ベクトル化の状態表示と subPC への自動委託 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 待ちが1000件以上で subPC にベクトル計算を任せ、状態を portal に表示する。

**Architecture:** 待ちと書き込みは notePC の embedder のまま。委託中は embedder が CPU 計算を止め、16件ずつの文章を subpc-control の新しい rag 用 Unix socket に送る。デーモンは SSH トンネル越しに subPC の WSL 上の埋め込みコンテナへ中継する。subPC 側は状態を持たない。

**Tech Stack:** Python 3.13, FastAPI, onnxruntime（subPC は onnxruntime-gpu）, httpx（Unix socket transport）, subpc-control（標準ライブラリの http.server / unittest）

**Spec:** `rag/docs/specs/2026-12-11-embed-offload-design.md`

## Global Constraints
- 委託開始の閾値：待ち **1000件以上**（`RAG_OFFLOAD_THRESHOLD=1000`）。委託は待ちが **0** になるまで続ける。
- モデルは `intfloat/multilingual-e5-base`（ONNX、`Xenova/multilingual-e5-base`）。subPC の結果は返ったモデル名が一致しないものを捨てる。
- GPU と CPU のベクトル差：同じ文の cos 類似度 **0.999 以上**。
- ゲーム稼働中（中継が1件以上）で GPU メモリの空きが **2048 MiB 未満** なら委託しない・委託を止める。
- 書き込むのは notePC の embedder だけ。api は 127.0.0.1 のみのまま。
- subpc-control の再起動は利用者が sudo で行う。中継 0 件のときだけ。
- 既存の待ちを失わない。embedder の作り直しで失ってよいのは処理中の1バッチ（16件）の計算だけ。

## Review Focus
- subPC がバッチ処理中に寝た・落ちた → その16件は未処理のまま残り、notePC の CPU に戻って続く（Task 4 `test_remote_failure_falls_back_and_keeps_pending`）。
- 委託中にゲームが subPC で始まった → 次の状態確認（60秒以内）で委託を止める（Task 4 `test_game_with_little_gpu_memory_stops_offload`）。
- オーケストレータの自動スリープが委託中に来る → デーモンが断り、委託終了後に通常どおり寝る（Task 3 `test_control_sleep_refused_while_rag_embedding`）。
- subPC が別のモデル・次元のベクトルを返す → 保存せず CPU に戻る（Task 4 `test_wrong_model_from_remote_is_not_stored`）。
- デーモン再起動でトンネルが消える → 中継エラーとして扱い CPU に戻り、10分後に再挑戦（Task 4 の fallback テストで同じ経路）。

---

### Task 1: 処理状況の記録と portal 表示

**Files:**
- Create: `rag/app/embed_stats.py`
- Modify: `rag/app/embedder.py`（`Worker.run_once` で記録、`/health` に追加）
- Modify: `rag/app/api.py`（`/v1/status` に `embedder` を追加）
- Modify: `portal/app/rag.py`, `portal/app/templates/rag.html`（状態パネル）
- Test: `rag/tests/test_embed_stats.py`, `rag/tests/test_api.py`

**Interfaces:**
- Produces: `class EmbedStats(clock=time.monotonic)`：`record(n: int) -> None`、`set_mode(mode: str, error: str | None = None) -> None`、`snapshot(pending: int) -> dict`。`snapshot` は `{"mode", "per_minute", "eta_minutes", "last_error", "pending"}`。`mode` は `"cpu" | "waking" | "subpc" | "subpc_cpu"`。`per_minute` は直近5分の処理件数から計算（記録がなければ `None`）。`eta_minutes = ceil(pending / per_minute)`（`per_minute` が `None` か 0 なら `None`）。
- Produces: embedder `GET /health` に `"stats": EmbedStats.snapshot(...)` を追加。api `GET /v1/status` に `"embedder": dict | None`（embedder の `/health` を 2秒で取得、失敗は `None`）。

- [ ] **Step 1: テストを書く** — `test_rate_and_eta_from_last_five_minutes`（clock を差し替え、0秒で16件・60秒で16件記録 → 時刻120秒で `per_minute == 16.0`、`pending=160` で `eta_minutes == 10`）、`test_old_records_drop_out`（400秒前の記録だけなら `per_minute is None`）、`test_mode_and_error`（`set_mode("subpc")` → `snapshot(0)["mode"] == "subpc"`、`set_mode("cpu", "応答なし")` → `last_error == "応答なし"`）。`test_api.py` に `test_status_includes_embedder_or_none`（embedder 不通でも 200 で `embedder is None`）。
- [ ] **Step 2: 失敗を確認** — `docker run --rm --network none -v $PWD:/app -w /app fk-rag python -m pytest -q tests/test_embed_stats.py tests/test_api.py` → FAIL
- [ ] **Step 3: 実装** — `EmbedStats` は lock 付き deque。`Worker` に `stats: EmbedStats | None = None` を足し、保存後に `record(len(rows))`。
- [ ] **Step 4: 通ることを確認** — 同じコマンドで全件 PASS。
- [ ] **Step 5: portal のパネル** — `/rag` ページ上部に「ベクトル化」パネル：待ち件数、件/分、終わる目安（分）、処理場所（cpu=notePC CPU、waking=subPC 起動中、subpc=subPC GPU、subpc_cpu=subPC CPU）、直近のエラー。`embedder` が `None` なら「状態を取得できません」。fk-lab デザインに合わせる。
- [ ] **Step 6: 反映（今の処理に影響なし）** — `cd rag && docker compose up -d --build api`、`cd portal && docker compose up -d --build portal`。**embedder はこの時点では作り直さない**（Task 4 でまとめて）。`/rag` で待ち件数が出て、他は「—」表示であることを確認。

### Task 2: subPC の埋め込みサーバーと GPU 確認

**Files:**
- Create: `rag/app/remote_embed.py`, `rag/Dockerfile.remote`, `rag/requirements-remote.txt`
- Modify: `rag/app/embedder.py`（`Embedder.load` に `providers` 引数）
- Test: `rag/tests/test_remote_embed.py`

**Interfaces:**
- Produces: `Embedder.load(model_name, cache_dir, *, threads=2, providers: list[str] | None = None)`（`None` は `["CPUExecutionProvider"]`）。
- Produces: subPC コンテナ `fk-rag-embed-remote`、ポート 8099。`POST /embed {"texts": [str, ...]}`（最大32件、1件4000字で切る）→ `{"vectors": [[float]*768], "model": str, "device": "cuda" | "cpu"}`。`GET /health` → `{"model_loaded": bool, "model": str, "device": str}`。入力は `passages()` と同じく `"passage: "` を付けて正規化。
- 環境変数：`RAG_EMBED_MODEL`、`RAG_EMBED_DEVICE=auto|cuda|cpu`（auto は CUDA が使えれば CUDA）。

- [ ] **Step 1: テストを書く** — 偽の encode_raw を使い `test_embed_returns_normalized_vectors_and_model`（2件 → ベクトル2本、各ノルム 1±1e-6、`model` が設定値）、`test_embed_rejects_more_than_32_texts`（33件 → 422）。
- [ ] **Step 2: 失敗を確認 → Step 3: 実装 → Step 4: PASS 確認**（Task 1 と同じコマンド）。
- [ ] **Step 5: GPU の確認（subPC だけ）** — `subpc wake` → `subpc docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`。
  - 成功 → `Dockerfile.remote` は CUDA 12 / cuDNN 9 入りの基盤 + `onnxruntime-gpu==1.20.1`。
  - 失敗 → **ここで止めて利用者に報告**：(a) WSL への NVIDIA Container Toolkit 導入の手順と危険、(b) subPC の CPU で `RAG_EMBED_DEVICE=cpu` の件/分を測った値（notePC は約80件/分）。利用者の判断で続ける。
- [ ] **Step 6: subPC でビルドと検証** — イメージ `fk-rag-remote` を subPC でビルドし、モデルは subPC のボリューム `fk-rag-models` に置く。notePC の CPU と subPC で同じ 50 文をベクトル化し、全件 cos ≥ 0.999 を確認。subPC の件/分を記録。確認後コンテナは止める。

### Task 3: subpc-control の rag 用操作口

**Files:**
- Create: `subpc-control/rag_embed.py`
- Modify: `subpc-control/daemon.py`（`RagHandler`、`create_servers`、`request_sleep` の前の確認）
- Modify: `subpc-control/config.json`（`rag_socket_dir`、`rag_socket_uid`、`rag_embed`）、`subpc-control/systemd/subpc-control.service`（`RuntimeDirectory` に `subpc-rag`）、`subpc-control/README.md`
- Test: `subpc-control/tests/test_rag.py`

**Interfaces:**
- Consumes: Task 2 のコンテナ名・ポート・`POST /embed`。
- Produces: socket `/run/subpc-rag/rag.sock`（所有者 `rag_socket_uid`=1000、0600）。
  - `GET /status` → `{"state", "relays": int, "gpu_free_mib": int | None, "embed": "stopped" | "running"}`
  - `POST /wake` → 既存 `wake()`（operation_lock 内）
  - `POST /embed/start` → コンテナ起動（`docker run -d --rm --name fk-rag-embed-remote [--gpus all] -p 8099:8099 -v fk-rag-models:/models fk-rag-remote`、既に動いていれば何もしない）と SSH トンネル（`127.0.0.1:<空きポート>` → WSL の IP:8099）を張り、`/health` が `model_loaded` になるまで最大180秒待つ。中継が1件以上で `gpu_free_mib < 2048` なら `PortalRefused`（409）。
  - `POST /embed` `{"texts": [...]}` → トンネル越しにそのまま中継して結果を返す（応答待ち60秒）。この socket の本文上限は 1 MiB（既存の 16 KiB とは別）。
  - `POST /embed/stop` → トンネルを閉じ、コンテナを止める。
- Produces: `Bridge.rag_active() -> bool`：start 後 stop 前、かつ最後の `/embed` から 120秒以内なら True。control.sock の `/sleep`（オーケストレータ）は `rag_active()` の間 `PortalRefused("RAG のベクトル化を subPC で処理中です")` で断る。オーケストレータは既存どおり「保留」として次回やり直す（オーケストレータは変更しない）。

- [ ] **Step 1: テストを書く**（`run_docker`・トンネル・`metrics` を patch）— `test_start_refused_when_game_running_and_gpu_short`（中継1件・空き1024 → 409）、`test_start_allowed_when_no_game`、`test_embed_proxies_texts_and_marks_active`、`test_stop_closes_tunnel_and_container`、`test_control_sleep_refused_while_rag_embedding`、`test_control_sleep_allowed_after_rag_idle_120s`、`test_rag_socket_owned_by_configured_uid`、`test_rag_socket_body_limit_1mib`。
- [ ] **Step 2: 失敗を確認** — `cd subpc-control && python3 -m unittest discover -s tests` → FAIL
- [ ] **Step 3: 実装 → Step 4: 全テスト PASS**（既存の test_bridge / test_portal / test_wake も通ること）。
- [ ] **Step 5: 利用者に再起動を依頼** — `subpc status` で中継 0 件を確認してから、利用者が `sudo systemctl restart subpc-control` を実行。再起動後、portal の subPC 表示とオーケストレータの状態が今まで通りであること、`/run/subpc-rag/rag.sock` ができていることを確認。

### Task 4: embedder の自動委託

**Files:**
- Create: `rag/app/offload.py`
- Modify: `rag/app/embedder.py`（`Worker` が委託先を使う、`main` で組み立て）、`rag/app/config.py`、`rag/compose.yml`（embedder に `/run/subpc-rag:/run/subpc-rag`）、`rag/.env.example`、`rag/README.md`
- Test: `rag/tests/test_offload.py`

**Interfaces:**
- Consumes: Task 1 `EmbedStats.set_mode`、Task 3 の rag.sock API。
- Produces: `class RagSocketClient(path: str)`：`status() -> dict`、`wake()`、`start()`、`embed(texts: list[str]) -> dict`、`stop()`（httpx の `HTTPTransport(uds=path)`、失敗は `OffloadError`）。
- Produces: `class Offloader(client, stats, *, model: str, threshold=1000, retry_seconds=600, check_seconds=60, clock=time.monotonic)`：
  - `tick(pending: int) -> None`：モード遷移。cpu かつ `pending >= threshold` かつ再挑戦待ちでない → waking（wake → start）→ subpc。subpc かつ `pending == 0` → stop → cpu。subpc 中は `check_seconds` ごとに `status()`、中継≥1 かつ `gpu_free_mib < 2048` → stop → cpu（再挑戦待ちに入る）。
  - 委託中のモードは、`embed()` が返す `device` が `"cuda"` なら `"subpc"`、`"cpu"` なら `"subpc_cpu"`。
  - `active -> bool`
  - `passages(texts) -> list[list[float]]`：`embed()` を呼び、`model` 不一致・ベクトル数や次元（768）の不一致は `OffloadError`。
  - `fail(error) -> None`：cpu に戻し、`stats.set_mode("cpu", 理由)`、`retry_seconds` 後まで再挑戦しない。stop は試すが失敗は無視。
- `Worker.run_once`：`offloader.tick(pending_count)` の後、`offloader.active` なら `offloader.passages`、`OffloadError` なら `fail` して同じ行を CPU で処理。行の取得と保存は今と同じ（保存されなかった行は未処理のまま）。
- 設定：`RAG_OFFLOAD_THRESHOLD`（既定1000）、`RAG_OFFLOAD_SOCKET`（既定 `/run/subpc-rag/rag.sock`、ファイルがなければ委託しない）。

- [ ] **Step 1: テストを書く**（偽 client、clock 差し替え）— `test_starts_at_threshold_not_below`（999 → cpu、1000 → wake・start が呼ばれ subpc）、`test_keeps_offloading_until_zero`（subpc 中に 500 → subpc のまま、0 → stop・cpu）、`test_remote_failure_falls_back_and_keeps_pending`（embed が例外 → 行は CPU で処理され保存、モード cpu、`last_error` あり、599秒後は再挑戦せず 600秒後に再挑戦）、`test_wrong_model_from_remote_is_not_stored`、`test_game_with_little_gpu_memory_stops_offload`、`test_no_socket_means_cpu_only`。
- [ ] **Step 2: 失敗を確認 → Step 3: 実装 → Step 4: 全テスト PASS**（Task 1 のコマンドで全体）。
- [ ] **Step 5: 切り替え** — `cd rag && docker compose up -d --build embedder`（失うのは処理中の最大16件の計算だけ）。`/v1/status` の `embedder.stats.mode` を見て、待ちが1000以上なら `waking` → `subpc` になり、件/分が上がることを確認。待ち 0 で `cpu` に戻り、subPC のコンテナが止まり、15分後にオーケストレータの自動スリープで subPC が寝ることを確認。
