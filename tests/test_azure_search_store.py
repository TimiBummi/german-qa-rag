"""AzureSearchStore with a fake SearchClient (no network): which query each mode sends."""

import pytest

from qa.stores import AzureSearchStore


class FakeSearchClient:
    def __init__(self):
        self.calls = []

    def search(self, search_text=None, **kwargs):
        self.calls.append({"search_text": search_text, **kwargs})
        return [{"id": "p1", "title": "T", "content": "Text 1", "@search.score": 0.9}]

    def get_document_count(self):
        return 3014


def run(mode, texts=("Wann?",)):
    client = FakeSearchClient()
    result = AzureSearchStore(client, mode, workers=1).search_many([[0.1, 0.2]], k=3, texts=list(texts) if texts else None)
    return client.calls[0], result


def test_vector_mode_sends_only_the_vector():
    call, [[p]] = run("vector", texts=None)
    assert call["search_text"] is None
    [vq] = call["vector_queries"]
    assert vq.fields == "contentVector" and vq.k_nearest_neighbors == 3 and list(vq.vector) == [0.1, 0.2]
    assert (p.id, p.text, p.title, p.score) == ("p1", "Text 1", "T", 0.9)


def test_text_mode_sends_only_the_question():
    call, _ = run("text")
    assert call["search_text"] == "Wann?" and "vector_queries" not in call
    assert call["top"] == 3


def test_hybrid_mode_sends_both():
    call, _ = run("hybrid")
    assert call["search_text"] == "Wann?" and len(call["vector_queries"]) == 1


def test_keyword_modes_need_the_question_text():
    with pytest.raises(ValueError):
        run("hybrid", texts=None)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        AzureSearchStore(FakeSearchClient(), "semantic")


def test_many_questions_keep_order():
    client = FakeSearchClient()
    store = AzureSearchStore(client, "hybrid", workers=4)
    store.search_many([[0.1]] * 5, k=1, texts=[f"q{i}" for i in range(5)])
    assert sorted(c["search_text"] for c in client.calls) == [f"q{i}" for i in range(5)]
