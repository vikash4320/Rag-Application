"""Vector store: ChromaDB (persistent) + local BGE embeddings."""
import chromadb
from sentence_transformers import SentenceTransformer
import config


class VectorStore:
    def __init__(self):
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        self.client = chromadb.PersistentClient(path=config.DB_DIR)
        self.col = self.client.get_or_create_collection(
            config.COLLECTION, metadata={"hnsw:space": "cosine"})

    def _embed(self, texts: list[str]):
        return self.embedder.encode(texts, normalize_embeddings=True,
                                    show_progress_bar=False).tolist()

    def add_chunks(self, chunks: list[dict], batch=64) -> int:
        for i in range(0, len(chunks), batch):
            b = chunks[i:i + batch]
            self.col.upsert(
                ids=[c["id"] for c in b],
                documents=[c["text"] for c in b],
                metadatas=[c["meta"] for c in b],
                embeddings=self._embed([c["text"] for c in b]),
            )
        return len(chunks)

    def delete_source(self, source: str):
        self.col.delete(where={"source": source})

    def sources(self) -> list[str]:
        data = self.col.get(include=["metadatas"])
        return sorted({m["source"] for m in data["metadatas"]})

    def all_chunks(self) -> list[dict]:
        data = self.col.get(include=["documents", "metadatas"])
        return [{"id": i, "text": d, "meta": m}
                for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]

    def vector_search(self, query: str, n: int, source: str | None = None) -> list[dict]:
        if self.col.count() == 0:
            return []
        q = self._embed([config.BGE_QUERY_PREFIX + query])
        res = self.col.query(query_embeddings=q, n_results=min(n, self.col.count()),
                             where={"source": source} if source else None)
        return [{"id": i, "text": d, "meta": m}
                for i, d, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])]
