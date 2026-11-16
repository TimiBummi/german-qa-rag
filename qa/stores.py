"""Vector stores. Currently ChromaDB (persistent or in-memory); Azure AI Search follows."""

from typing import Protocol, Sequence

from qa.data import Passage

COLLECTION_PREFIX = "germanquad"


def collection_name(embedder_key: str) -> str:
    """One collection per embedder: vectors from different models can't share an index.

    SBERT keeps the original name "germanquad" so existing indexes still work.
    """
    return COLLECTION_PREFIX if embedder_key == "sbert" else f"{COLLECTION_PREFIX}_{embedder_key}"


class VectorStore(Protocol):
    def search_many(self, vectors: Sequence[Sequence[float]], k: int) -> list[list[Passage]]: ...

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

    def search_many(self, vectors: Sequence[Sequence[float]], k: int) -> list[list[Passage]]:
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
