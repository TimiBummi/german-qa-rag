"""
HTTP API for the RAG pipeline (FastAPI). Runs fully on Azure: text-embedding-3-small →
Azure AI Search (hybrid) → gpt-4.1-mini, all keyless via the container's managed identity.

    GET  /health   liveness probe, no auth, no Azure calls
    POST /ask      {"question": "..."} → answer + sources + token usage   (header X-API-Key)

Configuration (environment variables, see qa/config.py):
    API_KEY                                 required; requests without it get 401
    EMBEDDER=azure STORE=azure_search GENERATOR=azure SEARCH_MODE=hybrid PROMPT_VARIANT=A
    AZURE_OPENAI_ENDPOINT, AZURE_SEARCH_ENDPOINT
    APPLICATIONINSIGHTS_CONNECTION_STRING   optional; enables tracing to Application Insights

Run locally:
    API_KEY=dev uvicorn service.main:app --reload
"""

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

MAX_QUESTION_CHARS = 500  # cost guard: a question can't smuggle in a huge prompt

log = logging.getLogger("german-qa")

# Tracing must be configured before FastAPI is instrumented, i.e. before the app object exists.
if os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING"):
    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor(logger_name="german-qa")

from opentelemetry import trace  # noqa: E402  (no-op tracer when Azure Monitor isn't configured)

tracer = trace.get_tracer("german-qa")


# ── Schemas ──────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS, examples=["Wo wird der Aufzug getestet?"])


class Source(BaseModel):
    id: str
    title: str
    score: float | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    prompt_tokens: int
    completion_tokens: int
    filtered: bool
    seconds: float


# ── App ──────────────────────────────────────────────────────────────────────

def build_default_pipeline():
    from qa.config import Settings
    from qa.pipeline import build_pipeline

    return build_pipeline(Settings())


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("API_KEY"):
        raise RuntimeError("API_KEY is not set: refusing to start an open endpoint")
    if getattr(app.state, "pipeline", None) is None:  # tests inject a fake pipeline
        app.state.pipeline = build_default_pipeline()
    yield


app = FastAPI(title="German QA RAG", version="0.3.0", lifespan=lifespan)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)) -> None:
    expected = os.environ.get("API_KEY", "")
    if not key or not secrets.compare_digest(key, expected):  # constant-time compare
        raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
def ask(body: AskRequest, request: Request):
    from qa.pipeline import format_context

    pipeline = request.app.state.pipeline
    t0 = time.perf_counter()
    with tracer.start_as_current_span("rag.ask") as span:
        with tracer.start_as_current_span("rag.retrieve"):
            passages = pipeline.retrieve(body.question)
        with tracer.start_as_current_span("rag.generate"):
            c = pipeline.generator.complete(body.question, format_context(passages))
        span.set_attribute("rag.passage_ids", [p.id for p in passages])
        span.set_attribute("gen_ai.usage.input_tokens", c.prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", c.completion_tokens)
        span.set_attribute("rag.content_filtered", c.filtered)
    seconds = time.perf_counter() - t0
    log.info("ask ok", extra={"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                              "seconds": round(seconds, 2)})
    return AskResponse(
        answer=c.text,
        sources=[Source(id=p.id, title=p.title, score=p.score, snippet=p.text[:300]) for p in passages],
        prompt_tokens=c.prompt_tokens,
        completion_tokens=c.completion_tokens,
        filtered=c.filtered,
        seconds=round(seconds, 2),
    )
