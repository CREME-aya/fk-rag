# fk-lab RAG（記憶庫）

LLM が記憶・資料を書き込み、ベクトル検索で取り出す。人間は画面から検索・閲覧する。
設計：`docs/specs/2026-12-10-rag-design.md`　第1弾の計画：`docs/plans/2026-12-10-rag-phase1.md`

## サービス（docker compose）
| サービス | 役割 | ポート |
|---|---|---|
| api | HTTP と MCP（`/mcp`）。書き込みはここだけ | `${RAG_LAN_BIND}:8096` |
| embedder | CPU でベクトル化（ONNX、優先度低） | 内部 8097 |
| web | 人間用の検索画面 | `127.0.0.1:8098` |

データは `/srv/data/rag/`（`repo/` が Git の正本、`assets/` が画像、`db/` が索引と操作ログ）。

## 起動
```
cp .env.example .env            # RAG_INTERNAL_TOKEN を乱数に
cp clients.example.yaml clients.yaml
docker compose up -d --build
```

## 接続元（LLM）の追加
1. トークンを作る：`python3 -c 'import secrets;print(secrets.token_urlsafe(32))'`
2. `printf %s TOKEN | sha256sum` の値を `clients.yaml` に書く（平文のトークンは書かない）。`allowed_ips` で接続元を絞れる。
3. `docker compose restart api`

## mainPC の Claude Code から使う
```
claude mcp add --transport http fk-rag http://<notePCのLAN IP>:8096/mcp \
  --header "Authorization: Bearer <トークン>" --header "X-RAG-Model: <モデル名>"
```

## subPC への委託
待ちが `RAG_OFFLOAD_THRESHOLD`（既定1000）件以上になると、embedder は subpc-control の `/run/subpc-rag/rag.sock` を通じて subPC を起こし、
埋め込みコンテナ（同じ `fk-rag` イメージ、CPU 16スレッドで約500件/分）に計算を任せる。保存は notePC のまま。
その間（起動待ちを含む）も notePC の CPU は待ちの末尾から並行して処理する。
待ちが0になるか、subPC でゲームが始まるか、失敗したら notePC の CPU に戻る（失敗後は10分あけて再挑戦）。
状態は portal の `/rag` の「ベクトル化」パネルと `/v1/status` の `embedder.stats` で見られる。
コードを変えたら subPC にイメージを送り直す（subpc-control の README を参照）。

## テスト
```
docker run --rm --network none -v $PWD:/app -w /app fk-rag python -m pytest -q
```

## 第2弾以降
Google Drive への restic バックアップ、アーカイブの実削除と復元、外部 LLM 用 OAuth と Cloudflare 公開、subPC の GPU 処理、ポータル表示。
