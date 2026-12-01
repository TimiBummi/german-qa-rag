"""FastAPI service with a fake pipeline (no Azure calls)."""

import pytest
from fastapi.testclient import TestClient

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


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    from service.main import app

    app.state.pipeline = FakePipeline()
    with TestClient(app) as c:
        yield c
    app.state.pipeline = None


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

    app.state.pipeline = FakePipeline()
    with pytest.raises(RuntimeError, match="API_KEY"):
        with TestClient(app):
            pass
    app.state.pipeline = None


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"
