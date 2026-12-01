"""Vector stores: ChromaDB (local, persistent or in-memory) and Azure AI Search (vector / keyword / hybrid)."""

import contextvars
from typing import Protocol, Sequence

from qa.data import Passage

COLLECTION_PREFIX = "germanquad"


def collection_name(embedder_key: str) -> str:
    """One collection per embedder: vectors from different models can't share an index.

    SBERT keeps the original name "germanquad" so existing indexes still work.
    """
    return COLLECTION_PREFIX if embedder_key == "sbert" else f"{COLLECTION_PREFIX}_{embedder_key}"


class VectorStore(Protocol):
    def search_many(self, vectors: Sequence[Sequence[float]], k: int,
                    texts: Sequence[str] | None = None) -> list[list[Passage]]: ...
    # texts = the raw questions, for stores that also do keyword search (Azure AI Search hybrid).

    def count(self) -> int: ...


class ChromaStore:
    def __init__(self, collection):
        self.collection = collection

    @classmethod
    def open(cls, path: str, name: str) -> "ChromaStore":
        import chromadb

        return cls(chromadb.PersistentClient(path=path).get_collection(name))

    @classmethod
    def create(cls, name: str, path: str | None = None) -> "ChromaStore":
        """Create an empty collection (deleting an existing one). path=None → in-memory."""
        import chromadb

        client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)
        return cls(client.create_collection(name=name, metadata={"hnsw:space": "cosine"}))

    def add(self, passages: Sequence[Passage], vectors: Sequence[Sequence[float]], batch_size: int = 256) -> None:
        for i in range(0, len(passages), batch_size):
            chunk = passages[i : i + batch_size]
            self.collection.add(
                ids=[p.id for p in chunk],
                embeddings=[list(v) for v in vectors[i : i + batch_size]],
                documents=[p.text for p in chunk],
                metadatas=[{"title": p.title} for p in chunk],
            )

    def search_many(self, vectors: Sequence[Sequence[float]], k: int,
                    texts: Sequence[str] | None = None) -> list[list[Passage]]:
        res = self.collection.query(
            query_embeddings=[list(v) for v in vectors],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            [
                Passage(id=pid, text=doc, title=(meta or {}).get("title", ""), score=1.0 - dist)
                for pid, doc, meta, dist in zip(ids, docs, metas, dists)
            ]
            for ids, docs, metas, dists in zip(res["ids"], res["documents"], res["metadatas"], res["distances"])
        ]

    def search(self, vector: Sequence[float], k: int) -> list[Passage]:
        return self.search_many([vector], k)[0]

    def count(self) -> int:
        return self.collection.count()


class AzureSearchStore:
    """Azure AI Search index with fields id, title, content (German analyzer) and contentVector.

    mode="vector"  nearest neighbours of the question embedding (HNSW, cosine) — same as Chroma
    mode="text"    keyword search only (BM25 over title + content)
    mode="hybrid"  both, merged by Reciprocal Rank Fusion (done by the service)
    """

    MODES = ("vector", "text", "hybrid")

    def __init__(self, client, mode: str = "hybrid", workers: int = 4):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.client, self.mode, self.workers = client, mode, workers

    @classmethod
    def open(cls, endpoint: str, index: str, mode: str = "hybrid") -> "AzureSearchStore":
        from azure.identity import DefaultAzureCredential
        from azure.search.documents import SearchClient

        return cls(SearchClient(endpoint, index, DefaultAzureCredential()), mode)

    def _search(self, vector: Sequence[float] | None, text: str | None, k: int) -> list[Passage]:
        from azure.search.documents.models import VectorizedQuery

        kwargs = {"top": k, "select": ["id", "title", "content"]}
        if self.mode in ("vector", "hybrid"):
            kwargs["vector_queries"] = [VectorizedQuery(vector=list(vector), k_nearest_neighbors=k, fields="contentVector")]
        search_text = text if self.mode in ("text", "hybrid") else None
        return [
            Passage(id=d["id"], text=d["content"], title=d.get("title") or "", score=d["@search.score"])
            for d in self.client.search(search_text=search_text, **kwargs)
        ]

    def search_many(self, vectors: Sequence[Sequence[float]], k: int,
                    texts: Sequence[str] | None = None) -> list[list[Passage]]:
        from concurrent.futures import ThreadPoolExecutor

        if self.mode != "vector" and texts is None:
            raise ValueError(f"mode={self.mode!r} needs the question texts")
        texts = texts or [None] * len(vectors)
        if len(vectors) == 1:  # the API's case: no thread, so tracing keeps the search under the request
            return [self._search(vectors[0], texts[0], k)]
        with ThreadPoolExecutor(self.workers) as pool:
            # copy_context: worker threads otherwise lose the caller's trace context (contextvars)
            futures = [pool.submit(contextvars.copy_context().run, self._search, v, t, k) for v, t in zip(vectors, texts)]
            return [f.result() for f in futures]

    def count(self) -> int:
        return self.client.get_document_count()
