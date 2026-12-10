"""Compare embedding models: top-1 accuracy per category (5 questions each) and CPU time per chunk."""
import sys
import time

import numpy as np

from app.embedder import Embedder

DOCS = {
    "ja": ["subPCはゲームが無いと15分後に自動でスリープする。", "Minecraftの停止前に参加者へ20秒の予告を出す。",
           "ポータルのデザインは細い罫線と控えめな色で統一する。", "バックアップは毎日Google Driveへ暗号化して送る。",
           "notePCはi7-8550Uでゲームサーバーと同居している。"],
    "mix": ["DockerのコンテナがあるとsubPCはsleepしない。", "rcon-cliでsayコマンドを送って告知する。",
            "Cloudflare Accessでログインを必須にする。", "SQLiteのFTS5 trigramで日本語を全文検索する。",
            "ONNX RuntimeでCPU推論を2スレッドに制限する。"],
    "en": ["The game PC suspends itself after fifteen idle minutes unless a container is running.",
           "Players receive a countdown message twenty seconds before the server stops.",
           "Daily encrypted snapshots are uploaded to cloud storage and kept for a year.",
           "Vector search finds passages by meaning rather than by exact keywords.",
           "The laptop shares its processor with game servers, so background work runs at low priority."],
}
QUERIES = {
    "ja": ["使っていないサブPCが眠る条件", "停止の予告は何秒前", "画面の見た目の方針", "控えはどこに保存する", "ノートPCの性能"],
    "mix": ["コンテナ稼働中にスリープしない理由", "ゲーム内への通知方法", "外部公開時の認証", "日本語の全文検索の仕組み", "推論のスレッド数"],
    "en": ["サブPCが自動で眠るまでの時間", "停止前の参加者への知らせ", "暗号化したバックアップの保存先", "キーワードではなく意味で探す方法", "ゲームと同居するPCでの処理の優先度"],
}


def evaluate(name):
    embedder = Embedder.load(name, "/models", threads=2)
    corpus = [d for docs in DOCS.values() for d in docs]
    started = time.process_time()
    vectors = np.array(embedder.passages(corpus))
    per_chunk = (time.process_time() - started) / len(corpus)
    scores = {}
    for category, queries in QUERIES.items():
        hits = 0
        for i, query in enumerate(queries):
            ranked = np.argsort(-(vectors @ np.array(embedder.query(query))))[:5]
            hits += corpus.index(DOCS[category][i]) in ranked[:1]
        scores[category] = hits / len(queries)
    print(f"{name}: top1 ja={scores['ja']:.0%} mix={scores['mix']:.0%} en(ja→en)={scores['en']:.0%} cpu/chunk={per_chunk*1000:.0f}ms")


for model in sys.argv[1:]:
    evaluate(model)
