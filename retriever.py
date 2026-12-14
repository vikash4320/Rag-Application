"""Hybrid retrieval: dense (vectors) + sparse (BM25) -> RRF fusion -> cross-encoder rerank."""
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import config


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, store):
        self.store = store
        self.reranker = CrossEncoder(config.RERANK_MODEL)
        self.refresh()

    def refresh(self):
        """Rebuild BM25 index (call after ingesting/deleting PDFs)."""
        self.chunks = self.store.all_chunks()
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

    def _bm25_search(self, query, n, source=None):
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            c = self.chunks[i]
            if source and c["meta"]["source"] != source:
                continue
            out.append(c)
            if len(out) >= n:
                break
        return out

    @staticmethod
    def rrf(rank_lists: list[list[dict]], k=config.RRF_K) -> list[dict]:
        """Reciprocal Rank Fusion across any number of ranked lists."""
        scores, items = {}, {}
        for lst in rank_lists:
            for rank, c in enumerate(lst):
                scores[c["id"]] = scores.get(c["id"], 0) + 1 / (k + rank + 1)
                items[c["id"]] = c
        return [items[i] for i in sorted(scores, key=scores.get, reverse=True)]

    def retrieve(self, queries: list[str], rerank_query: str,
                 top_k=config.FINAL_TOP_K, source: str | None = None) -> list[dict]:
        n = config.CANDIDATES_PER_RETRIEVER
        lists = []
        for q in queries:
            lists.append(self.store.vector_search(q, n, source))
            lists.append(self._bm25_search(q, n, source))
        fused = self.rrf(lists)[: n * 2]
        if not fused:
            return []
        scores = self.reranker.predict([(rerank_query, c["text"]) for c in fused])
        ranked = sorted(zip(fused, scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [{**c, "score": float(s)} for c, s in ranked]
