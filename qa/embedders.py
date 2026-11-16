"""Embedders: local SBERT or Azure OpenAI. Both map a list of texts to a list of vectors."""

from typing import Protocol, Sequence


class Embedder(Protocol):
    key: str  # short slug, used in collection / result names

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SbertEmbedder:
    key = "sbert"

    def __init__(self, model_name: str = "paraphrase-multilingual-mpnet-base-v2", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self._model.encode(
            list(texts), batch_size=self.batch_size, show_progress_bar=False
        ).tolist()


class AzureOpenAIEmbedder:
    key = "azure-te3small"

    def __init__(self, client, deployment: str = "text-embedding-3-small", batch_size: int = 64):
        self.client = client
        self.deployment = deployment
        self.batch_size = batch_size
        self.tokens_used = 0  # running total, for cost reporting

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.deployment, input=texts[i : i + self.batch_size])
            self.tokens_used += resp.usage.total_tokens
            # The API returns one item per input with an index; don't rely on ordering.
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return vectors
