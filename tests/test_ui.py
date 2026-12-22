"""Web UI logic without a browser: limiter, client IP, the answer handler, rendering."""

from datetime import date, timedelta
from types import SimpleNamespace

import gradio as gr
import pytest

from service.main import AgentResponse, AskResponse, Source
from service.ui import UsageLimiter, build_ui, client_ip, make_handler, render_agent

SRC = [Source(id="p1", title="Testturm", score=0.03, snippet="Der Testturm steht in Rottweil."),
       Source(id="p2", title="Rottweil", score=0.02, snippet="Rottweil ist alt.")]


def simple_response(question):
    return AskResponse(answer="In Rottweil.", sources=SRC[:1], prompt_tokens=900, completion_tokens=4,
                       filtered=False, seconds=1.2)


def agent_response(question, verified=True, searches=1):
    return AgentResponse(answer="In Rottweil.", quote="Der Testturm steht in Rottweil.", quote_verified=verified,
                         source_ids=["p1"], confidence="high", searches_made=searches,
                         queries=["Testturm", "Testturm Ort"][:searches], sources=SRC, model_calls=1,
                         prompt_tokens=1500, completion_tokens=60, filtered=False, seconds=2.0)


def fake_request(ip="1.2.3.4", xff=None):
    headers = {"x-forwarded-for": xff} if xff else {}
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=ip))


def handler(run_simple, run_agent, limiter):
    return make_handler(run_simple, run_agent, limiter)


# ── Limiter ──────────────────────────────────────────────────────────────────

def test_limiter_per_ip_and_per_day():
    lim = UsageLimiter(per_ip=2, per_day=3)
    assert lim.take("a") is None and lim.take("a") is None
    assert "2 Fragen" in lim.take("a")  # third question from the same IP
    assert lim.take("b") is None  # other visitor still fine
    assert "Tageslimit" in lim.take("c")  # total of 3 reached


def test_refused_questions_do_not_count():
    lim = UsageLimiter(per_ip=1, per_day=2)
    lim.take("a")
    for _ in range(5):
        lim.take("a")  # refused, must not use up the daily total
    assert lim.take("b") is None


def test_limiter_resets_next_day():
    day = [date(2026, 12, 21)]
    lim = UsageLimiter(per_ip=1, per_day=1, today=lambda: day[0])
    lim.take("a")
    assert lim.take("a") is not None
    day[0] += timedelta(days=1)
    assert lim.take("a") is None


# ── Client IP ────────────────────────────────────────────────────────────────

def test_client_ip_uses_the_last_forwarded_entry():
    # "6.6.6.6" was sent by the client itself (spoofable); the ingress appended the real address.
    assert client_ip(fake_request(xff="6.6.6.6, 9.9.9.9")) == "9.9.9.9"
    assert client_ip(fake_request(ip="5.5.5.5")) == "5.5.5.5"


# ── Handler ──────────────────────────────────────────────────────────────────

def test_simple_mode_calls_simple_rag():
    calls = []
    answer_fn = handler(lambda q: calls.append(("simple", q)) or simple_response(q),
                        lambda q: calls.append(("agent", q)) or agent_response(q), UsageLimiter(10, 10))
    answer, stats, sources = answer_fn(" Wo steht der Testturm? ", "Einfaches RAG", fake_request())
    assert calls == [("simple", "Wo steht der Testturm?")]
    assert answer == "In Rottweil." and "900 + 4 Tokens" in stats and "Testturm" in sources


def test_agent_mode_shows_quote_and_cited_sources_only():
    answer, stats, sources = handler(simple_response, agent_response, UsageLimiter(10, 10))("Wo steht der Testturm?", "Agent", fake_request())
    assert "> Der Testturm steht in Rottweil." in answer and "✓" in answer
    assert "Sicherheit: high" in stats
    assert "Testturm" in sources and "Rottweil ist alt" not in sources  # p2 retrieved but not cited


def test_ui_builds():
    assert isinstance(build_ui(simple_response, agent_response, UsageLimiter(1, 1)), gr.Blocks)


def test_unverified_quote_is_flagged_and_queries_shown():
    answer, stats, _ = render_agent(agent_response("x", verified=False, searches=2))
    assert "⚠ nicht wörtlich" in answer
    assert "2 Suchen" in stats and "„Testturm“ → „Testturm Ort“" in stats


@pytest.mark.parametrize("question", ["", "ab", "x" * 501])
def test_invalid_question_is_rejected_without_a_model_call(question):
    calls = []
    answer_fn = handler(lambda q: calls.append(q), lambda q: calls.append(q), UsageLimiter(10, 10))
    with pytest.raises(gr.Error):
        answer_fn(question, "Einfaches RAG", fake_request())
    assert calls == []


def test_limit_stops_before_the_model_is_called():
    calls = []
    answer_fn = handler(lambda q: calls.append(q) or simple_response(q), agent_response,
                        UsageLimiter(per_ip=1, per_day=10))
    answer_fn("Frage eins?", "Einfaches RAG", fake_request())
    with pytest.raises(gr.Error, match="1 Fragen"):
        answer_fn("Frage zwei?", "Einfaches RAG", fake_request())
    assert calls == ["Frage eins?"]
