"""
RAG agent: the model decides when and what to search, then answers in a fixed JSON schema.

Loop (at most `max_searches` searches per question, the prefetch included):

    question → search with the question itself (prefetch, no model call)
             → model ──tool call──> our code runs search_passages → results appended → model again
                  └──JSON answer──> parse + validate → quote check → done
    search limit reached → one last call with tool_choice="none": the model must answer from what it has

Prefetch (v2, 02.12.): v1 let the model ask for the first search itself. In the eval 94 % of questions needed exactly
that one search, so the first model round only produced a query ≈ the question: 3× the latency of /ask for nothing.
Now the first search runs like in /ask and the model only searches when those results aren't enough.
v2 also asks for complete 1–2 sentence answers (v1: 21 vs. 32 words, fewer "fully correct") and the shortest quote
(v1: ~270 chars; long copies garbled special characters).

The model never runs anything itself: a tool call is just a reply saying "please run search_passages
with these arguments". This module runs the search (embedding + Azure AI Search via the pipeline).

Guarantees:
- Valid JSON in our schema: structured outputs (`strict: true`) constrain decoding to the schema,
  Pydantic validates again on our side.
- Grounding: `quote` must occur verbatim in a passage the agent retrieved and cited → `quote_verified`.
  A failed check is reported, not hidden.

Passages are shown to the model as S1, S2, … instead of their 32-character MD5 ids: shorter, and the
model can't mistype a hash. We map the labels back.
"""

import json
import re
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, Literal

from pydantic import BaseModel, ValidationError

from qa.data import Passage
from qa.generators import sampling_params

try:  # spans show up in App Insights when the service runs with Azure Monitor; no-op otherwise
    from opentelemetry import trace

    _tracer = trace.get_tracer("german-qa")
    span = _tracer.start_as_current_span
except ImportError:  # pragma: no cover
    def span(name):
        return nullcontext()


Confidence = Literal["high", "medium", "low"]


class AgentOutput(BaseModel):
    """What the model must return. Field order = generation order: evidence first, then the answer."""

    quote: str
    answer: str
    source_ids: list[str]
    confidence: Confidence


# Structured-outputs schema for AgentOutput. Written out by hand so it's visible what strict mode needs:
# every property required, additionalProperties false.
OUTPUT_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "agent_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "quote": {"type": "string", "description": "Wörtlich kopierte Textstelle, die die Antwort belegt"},
                "answer": {"type": "string"},
                "source_ids": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            },
            "required": ["quote", "answer", "source_ids", "confidence"],
            "additionalProperties": False,
        },
    },
}

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_passages",
        "description": "Durchsucht die Wissensbasis (Abschnitte aus der deutschen Wikipedia) "
                       "mit Stichwort- und Vektorsuche und liefert die besten Textstellen.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Suchanfrage auf Deutsch"},
                "top_k": {"type": "integer", "description": "Anzahl Treffer, 1 bis 5"},
            },
            "required": ["query", "top_k"],
            "additionalProperties": False,
        },
    },
}

SYSTEM_PROMPT = """Du beantwortest Fragen auf Deutsch. Dein Wissen dafür kommt ausschließlich aus der Wissensbasis \
(Abschnitte aus der deutschen Wikipedia). Die Treffer einer ersten Suche mit der Frage selbst liegen schon vor; \
jeder Treffer hat eine Kennung wie S1, S2.

- Enthalten die Treffer die Antwort, antworte direkt. Nur wenn nicht: formuliere eine bessere Suchanfrage und suche \
mit search_passages erneut (höchstens {max_searches} Suchen insgesamt, die erste mitgezählt).
- quote: der kürzeste zusammenhängende Ausschnitt aus einem Treffer, der die Antwort belegt, höchstens ein Satz, \
Zeichen für Zeichen kopiert. Keine Auslassungen, kein „…“, nichts umformulieren.
- answer: eine vollständige Antwort in ein bis zwei ganzen Sätzen, in eigenen Worten, nur auf Grundlage der Treffer.
- source_ids: die Kennungen der Treffer, auf die sich die Antwort stützt (z. B. ["S2"]).
- confidence: high, medium oder low.
- Steht die Antwort in keinem Treffer, schreibe in answer „Die Antwort steht nicht in den gefundenen Quellen.“, \
lass quote leer und setze confidence auf low. Nutze kein Wissen außerhalb der Treffer."""

FINAL_NUDGE = "Das Suchlimit ist erreicht. Antworte jetzt mit den Treffern, die du hast."


# ── Quote check ──────────────────────────────────────────────────────────────

_QUOTE_MARKS = "\"'„“”‚‘’«»"


def normalize(text: str) -> str:
    """Collapse whitespace, ignore case and surrounding quotation marks. Nothing fuzzier on purpose."""
    return re.sub(r"\s+", " ", text).strip().strip(_QUOTE_MARKS).strip().casefold()


def quote_in_passages(quote: str, passages: list[Passage]) -> bool:
    """True if the whole quote occurs as one contiguous substring of one of the passages."""
    q = normalize(quote)
    return bool(q) and any(q in normalize(p.text) for p in passages)


# ── Agent ────────────────────────────────────────────────────────────────────

@dataclass
class AgentResult:
    answer: str
    quote: str = ""
    quote_verified: bool = False
    source_ids: list[str] = field(default_factory=list)  # real passage ids, cited by the model
    confidence: Confidence = "low"
    queries: list[str] = field(default_factory=list)  # one per search, in order
    passages: list[Passage] = field(default_factory=list)  # everything retrieved, deduplicated, in order
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    filtered: bool = False
    error: str | None = None  # set if the final message couldn't be parsed (e.g. cut off by the token limit)

    @property
    def searches_made(self) -> int:
        return len(self.queries)


def format_results(results: list[tuple[str, Passage]]) -> str:
    if not results:
        return "Keine Treffer."
    return "\n\n".join(f"[{label}] {p.title}\n{p.text}" for label, p in results)


class RAGAgent:
    def __init__(
        self,
        client,
        deployment: str,
        retrieve: Callable[[str, int], list[Passage]],
        max_searches: int = 3,
        default_k: int = 3,
        max_k: int = 5,
        max_tokens: int = 512,
        prefetch: bool = True,
        reasoning_effort="none",
    ):
        self.client = client
        self.deployment = deployment
        self.retrieve = retrieve
        self.max_searches = max_searches
        self.default_k = default_k
        self.max_k = max_k
        self.max_tokens = max_tokens  # per model call; JSON + quote need more room than a plain answer
        self.prefetch = prefetch
        self.reasoning_effort = reasoning_effort  # see qa.generators.sampling_params

    def run(self, question: str) -> AgentResult:
        from openai import BadRequestError

        res = AgentResult(answer="")
        labels: dict[str, Passage] = {}  # "S1" → passage
        label_of: dict[str, str] = {}  # passage id → "S1"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(max_searches=self.max_searches)},
            {"role": "user", "content": question},
        ]
        if self.prefetch:
            # Shown to the model as if it had called the tool itself, so "search again" is the natural next step.
            args = json.dumps({"query": question, "top_k": self.default_k}, ensure_ascii=False)
            messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": "prefetch", "type": "function", "function": {"name": "search_passages", "arguments": args}}]})
            messages.append({"role": "tool", "tool_call_id": "prefetch",
                             "content": self._run_search(question, self.default_k, res, labels, label_of)})

        while True:
            # Counting model rounds too ends the loop if the model keeps asking for something that isn't a search.
            final = res.searches_made >= self.max_searches or res.model_calls >= self.max_searches
            if final:
                messages.append({"role": "user", "content": FINAL_NUDGE})
            try:
                with span("agent.model_call"):
                    resp = self.client.chat.completions.create(
                        model=self.deployment,
                        messages=messages,
                        tools=[SEARCH_TOOL],
                        tool_choice="none" if final else "auto",
                        parallel_tool_calls=False,  # strict tools need it; also keeps the count simple
                        response_format=OUTPUT_SCHEMA,
                        **sampling_params(self.max_tokens, self.reasoning_effort),
                    )
            except BadRequestError as e:
                if getattr(e, "code", None) == "content_filter" or "content_filter" in str(e):
                    res.filtered, res.finish_reason = True, "content_filter"
                    return res
                raise
            res.model_calls += 1
            res.prompt_tokens += resp.usage.prompt_tokens
            res.completion_tokens += resp.usage.completion_tokens
            choice = resp.choices[0]
            msg = choice.message

            if msg.tool_calls and not final:
                messages.append(msg.model_dump(exclude_none=True))
                for call in msg.tool_calls:
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": self._search(call, res, labels, label_of)})
                continue

            res.finish_reason = choice.finish_reason
            if choice.finish_reason == "content_filter":
                res.filtered = True
                return res
            return self._finish(msg.content or "", res, labels)

    def _search(self, call, res: AgentResult, labels: dict, label_of: dict) -> str:
        if call.function.name != "search_passages":
            return f"Unbekanntes Werkzeug: {call.function.name}"
        args = json.loads(call.function.arguments)
        k = min(max(int(args.get("top_k") or self.default_k), 1), self.max_k)  # the model asks, we cap
        return self._run_search(args["query"], k, res, labels, label_of)

    def _run_search(self, query: str, k: int, res: AgentResult, labels: dict, label_of: dict) -> str:
        with span("agent.search") as s:
            passages = self.retrieve(query, k)
            if s is not None and hasattr(s, "set_attribute"):
                s.set_attribute("agent.query", query)
        res.queries.append(query)
        results = []
        for p in passages:
            if p.id not in label_of:
                label = f"S{len(labels) + 1}"
                labels[label], label_of[p.id] = p, label
                res.passages.append(p)
            results.append((label_of[p.id], p))
        return format_results(results)

    def _finish(self, content: str, res: AgentResult, labels: dict) -> AgentResult:
        try:
            out = AgentOutput.model_validate_json(content)
        except ValidationError as e:
            res.error = f"invalid final message ({res.finish_reason}): {e.errors()[0]['msg']}"
            return res
        cited = [labels[s] for s in out.source_ids if s in labels]  # labels the model made up are dropped
        res.answer, res.quote, res.confidence = out.answer.strip(), out.quote.strip(), out.confidence
        res.source_ids = [p.id for p in cited]
        res.quote_verified = quote_in_passages(out.quote, cited)
        return res


def build_agent(pipeline, max_searches: int = 3) -> RAGAgent:
    """Agent on top of an Azure pipeline: same chat deployment and the same search as /ask."""
    gen = pipeline.generator
    return RAGAgent(gen.client, gen.deployment, retrieve=lambda q, k: pipeline.retrieve(q, k),
                    max_searches=max_searches, default_k=pipeline.top_k, reasoning_effort=gen.reasoning_effort)
