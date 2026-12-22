"""FastAPI service with a fake pipeline (no Azure calls)."""

import pytest
from fastapi.testclient import TestClient

from qa.agent import AgentResult
from qa.data import Passage
from qa.generators import Completion


class FakeGenerator:
    def complete(self, question, context=""):
        self.context = context
        return Completion(text="In Rottweil.", prompt_tokens=900, completion_tokens=4, finish_reason="stop",
                          filtered=False)


class FakePipeline:
    def __init__(self):
        self.generator = FakeGenerator()

    def retrieve(self, question, k=None):
        return [Passage(id="p1", text="Der Testturm steht in Rottweil. " * 20, title="Testturm", score=0.03)]


class FakeAgent:
    def run(self, question):
        p = Passage(id="p1", text="Der Testturm steht in Rottweil.", title="Testturm", score=0.03)
        return AgentResult(answer="In Rottweil.", quote="Der Testturm steht in Rottweil.", quote_verified=True,
                           source_ids=["p1"], confidence="high", queries=["Testturm Ort"], passages=[p],
                           model_calls=2, prompt_tokens=1500, completion_tokens=60)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    from service.main import app

    app.state.pipeline, app.state.agent = FakePipeline(), FakeAgent()
    with TestClient(app) as c:
        yield c
    app.state.pipeline = app.state.agent = None


def test_health_needs_no_key(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_rejects_missing_and_wrong_key(client):
    assert client.post("/ask", json={"question": "Wo?"}).status_code == 401
    assert client.post("/ask", json={"question": "Wo?"}, headers={"X-API-Key": "nope"}).status_code == 401


def test_ask_returns_answer_sources_and_usage(client):
    r = client.post("/ask", json={"question": "Wo wird der Aufzug getestet?"}, headers={"X-API-Key": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "In Rottweil."
    assert body["sources"][0]["id"] == "p1" and len(body["sources"][0]["snippet"]) == 300
    assert (body["prompt_tokens"], body["completion_tokens"], body["filtered"]) == (900, 4, False)


def test_ask_rejects_overlong_question(client):
    r = client.post("/ask", json={"question": "x" * 501}, headers={"X-API-Key": "secret"})
    assert r.status_code == 422


def test_refuses_to_start_without_api_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    from service.main import app

    app.state.pipeline, app.state.agent = FakePipeline(), FakeAgent()
    with pytest.raises(RuntimeError, match="API_KEY"):
        with TestClient(app):
            pass
    app.state.pipeline = app.state.agent = None


def test_root_redirects_to_ui(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/ui"


def test_ui_page_is_served_without_key(client):
    r = client.get("/ui/")
    assert r.status_code == 200 and "German QA RAG" in r.text


def test_ask_agent_needs_key_and_returns_verified_quote(client):
    assert client.post("/ask-agent", json={"question": "Wo?"}).status_code == 401
    r = client.post("/ask-agent", json={"question": "Wo steht der Testturm?"}, headers={"X-API-Key": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "In Rottweil." and body["quote_verified"] is True
    assert (body["searches_made"], body["queries"], body["model_calls"]) == (1, ["Testturm Ort"], 2)
    assert body["sources"][0]["id"] == "p1"


def test_ask_agent_rejects_overlong_question(client):
    r = client.post("/ask-agent", json={"question": "x" * 501}, headers={"X-API-Key": "secret"})
    assert r.status_code == 422
