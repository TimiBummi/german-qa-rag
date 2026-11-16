"""ChromaStore + RAGPipeline with a fake embedder (in-memory, no models, no network)."""

from qa.data import Passage
from qa.pipeline import RAGPipeline
from qa.stores import ChromaStore, collection_name

VOCAB = ["mauer", "dom", "aufzug"]


class KeywordEmbedder:
    """One dimension per vocabulary word — enough to make retrieval deterministic."""

    key = "fake"

    def embed(self, texts):
        return [[float(w in t.lower()) + 0.01 for w in VOCAB] for t in texts]


class EchoGenerator:
    def generate(self, question, context=""):
        return f"{question}|{context}"


PASSAGES = [
    Passage("p1", "Die Mauer wurde 1961 gebaut.", "Berlin"),
    Passage("p2", "Der Dom steht in Köln.", "Köln"),
    Passage("p3", "Ein seilloser Aufzug.", "Aufzug"),
]


def make_pipeline(top_k=1):
    store = ChromaStore.create("test")
    emb = KeywordEmbedder()
    store.add(PASSAGES, emb.embed([p.text for p in PASSAGES]))
    return RAGPipeline(emb, store, EchoGenerator(), top_k=top_k)


def test_retrieve_returns_matching_passage_with_title_and_score():
    top = make_pipeline().retrieve("Wo steht der Dom?")
    assert [p.id for p in top] == ["p2"]
    assert top[0].title == "Köln"
    assert 0.9 < top[0].score <= 1.0


def test_retrieve_many_batches_questions():
    results = make_pipeline().retrieve_many(["Mauer?", "Aufzug?"])
    assert [r[0].id for r in results] == ["p1", "p3"]


def test_answer_passes_retrieved_context_to_generator():
    ans = make_pipeline().answer("Mauer?")
    assert ans.text == "Mauer?|Die Mauer wurde 1961 gebaut."
    assert ans.passages[0].id == "p1"


def test_collection_name_per_embedder():
    assert collection_name("sbert") == "germanquad"  # backwards compatible
    assert collection_name("azure-te3small") == "germanquad_azure-te3small"
