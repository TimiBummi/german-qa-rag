"""RAG pipeline: embed question → retrieve top-k passages → generate answer."""

from dataclasses import dataclass

from qa.config import Settings
from qa.data import Passage
from qa.embedders import Embedder
from qa.generators import Generator
from qa.stores import VectorStore, collection_name


def format_context(passages: list[Passage]) -> str:
    """Join passages the same way as the original Mistral eval (blank line between)."""
    return "\n\n".join(p.text for p in passages)


@dataclass
class Answer:
    text: str
    passages: list[Passage]


class RAGPipeline:
    def __init__(self, embedder: Embedder, store: VectorStore, generator: Generator | None = None, top_k: int = 3):
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.top_k = top_k

    def retrieve(self, question: str, k: int | None = None) -> list[Passage]:
        return self.retrieve_many([question], k)[0]

    def retrieve_many(self, questions: list[str], k: int | None = None) -> list[list[Passage]]:
        return self.store.search_many(self.embedder.embed(questions), k or self.top_k, texts=questions)

    def answer(self, question: str) -> Answer:
        if self.generator is None:
            raise RuntimeError("Pipeline was built without a generator")
        passages = self.retrieve(question)
        return Answer(self.generator.generate(question, format_context(passages)), passages)


# ── Factories: build components from Settings ───────────────────────────────

def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "sbert":
        from qa.embedders import SbertEmbedder

        return SbertEmbedder(settings.sbert_model)
    from qa.azure_clients import make_openai_client
    from qa.embedders import AzureOpenAIEmbedder

    return AzureOpenAIEmbedder(make_openai_client(settings), settings.azure_embed_deployment)


def build_generator(settings: Settings) -> Generator:
    if settings.generator == "mistral":
        from qa.generators import MistralGenerator

        return MistralGenerator(settings.mistral_adapter)
    from qa.azure_clients import make_openai_client
    from qa.generators import AzureOpenAIGenerator

    return AzureOpenAIGenerator(
        make_openai_client(settings),
        settings.azure_chat_deployment,
        prompt=settings.prompt_variant,
        max_tokens=settings.max_answer_tokens,
        reasoning_effort=settings.reasoning_effort,
    )


def build_store(settings: Settings, embedder_key: str) -> VectorStore:
    if settings.store == "chroma":
        from qa.stores import ChromaStore

        return ChromaStore.open(settings.chroma_path, collection_name(embedder_key))
    if embedder_key != "azure-te3small":
        raise ValueError("The Azure AI Search index holds text-embedding-3-small vectors: use EMBEDDER=azure")
    if not settings.azure_search_endpoint:
        raise ValueError("AZURE_SEARCH_ENDPOINT is not set (see .env)")
    from qa.stores import AzureSearchStore

    return AzureSearchStore.open(settings.azure_search_endpoint, settings.azure_search_index, settings.search_mode)


def build_pipeline(settings: Settings | None = None, with_generator: bool = True) -> RAGPipeline:
    settings = settings or Settings()
    embedder = build_embedder(settings)
    store = build_store(settings, embedder.key)
    generator = build_generator(settings) if with_generator else None
    return RAGPipeline(embedder, store, generator, settings.top_k)
