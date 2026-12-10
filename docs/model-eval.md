# 埋め込みモデルの実測（2026-12-10、notePC i7-8550U、2スレッド）

| モデル | 日本語 | 英語混じり | 英語のみ（日本語で質問） | CPU時間/区切り（短文） |
|---|---|---|---|---|
| multilingual-e5-base | 60% | 80% | 20% | 51ms |
| multilingual-e5-small | 60% | 80% | 20% | 15ms |

- 指標：各5問のtop-1正解率（15文書の中で正解が1位か）。問題数が少ないため、差の判定には弱い。
- 700字の区切りでは e5-base が約0.69秒/区切り。
- 英語のみの資料を日本語で探すケースが弱い。e2eテスト（3文書）では上位3件に入った。
- 当面は e5-base のまま。言語をまたぐ検索を強くしたい場合は、bge-m3（重い、subPCのGPU向き）を候補に再評価する。
- 再実行：`docker run --rm -v $PWD:/app -v $PWD/models:/models -w /app -e PYTHONPATH=/app fk-rag python tools/model_eval.py <model>...`
