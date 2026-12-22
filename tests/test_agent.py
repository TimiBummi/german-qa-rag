"""RAGAgent with a scripted fake chat client (no network): loop, limit, schema, quote check."""

import json
from types import SimpleNamespace

import pytest

from qa.agent import AgentOutput, RAGAgent, normalize, quote_in_passages
from qa.data import Passage

TOWER = Passage(id="a" * 32, text="Der Testturm in Rottweil ist  246 Meter hoch.", title="Testturm", score=0.9)
OTHER = Passage(id="b" * 32, text="Rottweil ist die älteste Stadt Baden-Württembergs.", title="Rottweil", score=0.5)


def tool_reply(query, top_k=3, call_id="c1"):
    fn = SimpleNamespace(name="search_passages", arguments=json.dumps({"query": query, "top_k": top_k}))
    call = SimpleNamespace(id=call_id, type="function", function=fn)
    msg = SimpleNamespace(content=None, tool_calls=[call],
                          model_dump=lambda **kw: {"role": "assistant", "tool_calls": [
                              {"id": call_id, "type": "function",
                               "function": {"name": fn.name, "arguments": fn.arguments}}]})
    return msg, "tool_calls"


def final_reply(quote="Der Testturm in Rottweil ist 246 Meter hoch.", answer="246 Meter.", ids=("S1",),
                confidence="high", finish="stop"):
    content = json.dumps({"quote": quote, "answer": answer, "source_ids": list(ids), "confidence": confidence})
    return SimpleNamespace(content=content, tool_calls=None), finish


class FakeClient:
    """Returns the scripted replies in order and records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        msg, finish = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish)],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def make_agent(replies, passages=(TOWER, OTHER), max_searches=3, prefetch=False):
    """prefetch=False by default: most tests check the model-driven loop itself."""
    client = FakeClient(replies)
    searched = []

    def retrieve(q, k):
        searched.append((q, k))
        return list(passages)[:k]

    agent = RAGAgent(client, "gpt-5.4-mini", retrieve, max_searches=max_searches, prefetch=prefetch)
    return agent, client, searched


# ── Prefetch (v2) ────────────────────────────────────────────────────────────

def test_prefetch_answers_in_a_single_model_call():
    agent, client, searched = make_agent([final_reply()], prefetch=True)
    r = agent.run("Wie hoch ist der Testturm?")
    assert searched == [("Wie hoch ist der Testturm?", 3)]  # the question itself, default k
    assert (r.model_calls, r.searches_made, r.quote_verified) == (1, 1, True)
    msgs = client.requests[0]["messages"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "search_passages"  # looks like the model's own call
    assert msgs[3]["role"] == "tool" and "[S1] Testturm" in msgs[3]["content"]


def test_prefetch_counts_toward_the_search_limit():
    agent, client, searched = make_agent([tool_reply("besser"), final_reply()], max_searches=2, prefetch=True)
    r = agent.run("Frage?")
    assert [q for q, _ in searched] == ["Frage?", "besser"] and r.searches_made == 2
    assert [req["tool_choice"] for req in client.requests] == ["auto", "none"]


def test_search_then_answer():
    agent, client, searched = make_agent([tool_reply("Höhe Testturm Rottweil", 2), final_reply()])
    r = agent.run("Wie hoch ist der Testturm?")
    assert searched == [("Höhe Testturm Rottweil", 2)]
    assert (r.answer, r.searches_made, r.model_calls) == ("246 Meter.", 1, 2)
    assert r.source_ids == [TOWER.id] and r.quote_verified and r.confidence == "high"
    assert (r.prompt_tokens, r.completion_tokens) == (200, 20)
    # The model saw the passages under short labels, not under their hashes.
    tool_msg = client.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "[S1] Testturm" in tool_msg["content"] and TOWER.id not in tool_msg["content"]


def test_every_request_uses_strict_schema_and_single_tool_calls():
    agent, client, _ = make_agent([tool_reply("x"), final_reply()])
    agent.run("Wie hoch?")
    for req in client.requests:
        assert req["response_format"]["json_schema"]["strict"] is True
        assert req["parallel_tool_calls"] is False and req["temperature"] == 0
        assert req["reasoning_effort"] == "none" and "max_tokens" not in req


def test_search_limit_forces_an_answer_without_tools():
    replies = [tool_reply("q1"), tool_reply("q2"), final_reply(answer="Die Antwort steht nicht in den gefundenen "
                                                                     "Quellen.", quote="", ids=(), confidence="low")]
    agent, client, searched = make_agent(replies, max_searches=2)
    r = agent.run("Unbeantwortbar?")
    assert [q for q, _ in searched] == ["q1", "q2"] and r.searches_made == 2
    assert [req["tool_choice"] for req in client.requests] == ["auto", "auto", "none"]
    assert "Suchlimit" in client.requests[-1]["messages"][-1]["content"]
    assert not r.quote_verified and r.confidence == "low"


def test_tool_call_at_the_limit_is_not_executed():
    agent, _, searched = make_agent([tool_reply("q1"), tool_reply("q2")], max_searches=1)
    r = agent.run("Frage?")
    assert len(searched) == 1 and r.error is not None and r.answer == ""


def test_top_k_is_capped():
    agent, _, searched = make_agent([tool_reply("q", top_k=50), final_reply()])
    agent.run("Frage?")
    assert searched == [("q", 5)]


def test_invented_quote_is_flagged():
    agent, _, _ = make_agent([tool_reply("q"), final_reply(quote="Der Testturm ist 300 Meter hoch.")])
    r = agent.run("Wie hoch?")
    assert r.answer == "246 Meter." and r.quote_verified is False


def test_quote_from_an_uncited_passage_does_not_count():
    quote = "Rottweil ist die älteste Stadt Baden-Württembergs."  # in S2, but only S1 is cited
    agent, _, _ = make_agent([tool_reply("q"), final_reply(quote=quote, ids=("S1",))])
    assert agent.run("Frage?").quote_verified is False


def test_made_up_labels_are_dropped():
    agent, _, _ = make_agent([tool_reply("q"), final_reply(ids=("S1", "S9"))])
    assert agent.run("Frage?").source_ids == [TOWER.id]


def test_truncated_json_is_reported_not_raised():
    msg = SimpleNamespace(content='{"quote": "Der Testturm', tool_calls=None)
    agent, _, _ = make_agent([tool_reply("q"), (msg, "length")])
    r = agent.run("Frage?")
    assert r.answer == "" and r.finish_reason == "length" and "invalid" in r.error


def test_passages_are_deduplicated_across_searches():
    agent, client, _ = make_agent([tool_reply("q1", 2, "c1"), tool_reply("q2", 2, "c2"), final_reply()])
    r = agent.run("Frage?")
    assert [p.id for p in r.passages] == [TOWER.id, OTHER.id]
    assert "[S1]" in client.requests[2]["messages"][-1]["content"]  # same passage keeps its label


# ── Quote check ──────────────────────────────────────────────────────────────

def test_normalize_whitespace_case_and_quote_marks():
    assert normalize(" „Der  Turm\nist hoch“ ") == "der turm ist hoch"


@pytest.mark.parametrize("quote,ok", [
    ("Der Testturm in Rottweil ist 246 Meter hoch.", True),  # passage has a double space: ignored
    ("ist 246 Meter", True),
    ("Der Testturm … 246 Meter hoch.", False),  # ellipsis = not contiguous
    ("Der Testturm in Rottweil ist 246 Meter hoch und neu.", False),  # added words
    ("", False),
])
def test_quote_must_be_one_contiguous_span(quote, ok):
    assert quote_in_passages(quote, [TOWER, OTHER]) is ok


def test_schema_rejects_unknown_confidence():
    with pytest.raises(Exception):
        AgentOutput.model_validate_json('{"quote": "", "answer": "x", "source_ids": [], "confidence": "sure"}')
