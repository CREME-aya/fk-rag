"""Hybrid search: FTS (keywords) + kNN (meaning), merged with reciprocal rank fusion."""
import dataclasses
import logging
from dataclasses import dataclass

from app.dates import parse_relative
from app.index import Filters, Hit

log = logging.getLogger(__name__)
RRF_K = 60
DEPTH = 30


@dataclass
class SearchResult:
    hits: list
    range: tuple | None
    semantic: bool
    query: str = ""


class Searcher:
    def __init__(self, index, embed):
        self.index, self.embed = index, embed

    def search(self, query: str, *, filters: Filters, limit: int = 10, now) -> SearchResult:
        rest, span = parse_relative(query, now)
        if span and filters.start is None and filters.end is None:
            filters = dataclasses.replace(filters, start=span[0], end=span[1])
        if not rest:
            return SearchResult(self.index.recent(filters, limit), span, False, rest)
        lists = [self.index.fts(rest, filters=filters, limit=DEPTH)]
        semantic = False
        if self.embed is not None:
            try:
                lists.append(self.index.knn(self.embed(rest), filters=filters, limit=DEPTH))
                semantic = True
            except Exception as error:  # embedder down: keyword search still answers
                log.info("意味検索を使えません: %s", error)
        scores: dict[str, float] = {}
        hits: dict[str, Hit] = {}
        for ranked in lists:
            for rank, hit in enumerate(ranked):
                scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (RRF_K + rank + 1)
                hits.setdefault(hit.id, hit)
        ordered = sorted(hits.values(), key=lambda h: scores[h.id], reverse=True)[:limit]
        for hit in ordered:
            hit.score = scores[hit.id]
        return SearchResult(ordered, span, semantic, rest)
