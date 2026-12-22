"""
Web UI at /ui (Gradio), mounted into the same FastAPI app as the API.

Same container, direct Python calls: the UI runs the same functions as /ask and /ask-agent (same spans in
App Insights) and never needs the API key. A separate UI container would have to hold the key itself, so it
would add a deployment and a second cold start without adding security.

The UI is public, so it has its own cost guard instead of the key:
- per visitor (IP) and per day in total (UI_PER_IP_LIMIT=20, UI_DAILY_LIMIT=100). Counters live in memory → this only
  works with maxReplicas 1 (set in infra/main.bicep), and a restart resets them. Fine for a demo.
- one question at a time (Gradio's queue runs each event with concurrency 1)
- the hard ceiling stays the deployment's TPM limit.
"""

import os
import threading
from collections import defaultdict
from datetime import date
from typing import Callable

import gradio as gr

MODES = {"Einfaches RAG": "simple", "Agent": "agent"}
EXAMPLES = [
    "Wie hoch ist der Testturm in Rottweil?",
    "Wer hat den seillosen Aufzug entwickelt?",
    "Seit wann ist Zypern EU-Mitglied?",
]


class UsageLimiter:
    """Counts questions per IP and in total; both reset when the day changes."""

    def __init__(self, per_ip: int, per_day: int, today: Callable[[], date] = date.today):
        self.per_ip, self.per_day, self.today = per_ip, per_day, today
        self._lock = threading.Lock()
        self._day = today()
        self._total = 0
        self._by_ip: dict[str, int] = defaultdict(int)

    def _roll(self) -> None:
        if self.today() != self._day:
            self._day, self._total, self._by_ip = self.today(), 0, defaultdict(int)

    def take(self, ip: str) -> str | None:
        """Count one question. Returns None if allowed, else the reason (shown to the user)."""
        with self._lock:
            self._roll()
            if self._total >= self.per_day:
                return "Das Tageslimit der Demo ist erreicht. Morgen geht es weiter."
            if self._by_ip[ip] >= self.per_ip:
                return f"Du hast heute schon {self.per_ip} Fragen gestellt. Morgen geht es weiter."
            self._total += 1
            self._by_ip[ip] += 1
            return None


def client_ip(request: gr.Request | None) -> str:
    """The visitor's IP behind the Container Apps ingress.

    The ingress *appends* the address it sees to X-Forwarded-For. Entries before it come from the client and can
    be made up, so only the last one counts.
    """
    if request is None:
        return "unknown"
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


# ── Rendering ────────────────────────────────────────────────────────────────

def _sources_md(sources) -> str:
    return "\n\n".join(f"**{i}. {s.title}**  \n{s.snippet}…" for i, s in enumerate(sources, 1)) or "Keine Quellen."


def render_simple(r) -> tuple[str, str, str]:
    stats = f"{r.seconds:.1f} s · {r.prompt_tokens} + {r.completion_tokens} Tokens · 1 Suche"
    return r.answer, stats, _sources_md(r.sources)


def render_agent(r) -> tuple[str, str, str]:
    answer = r.answer
    if r.quote:
        badge = "✓ wörtlich in der Quelle gefunden" if r.quote_verified else "⚠ nicht wörtlich in der Quelle gefunden"
        answer += f"\n\n> {r.quote}\n\n<small>{badge}</small>"
    searches = "Suche" if r.searches_made == 1 else "Suchen"
    stats = (f"{r.seconds:.1f} s · {r.prompt_tokens} + {r.completion_tokens} Tokens · {r.searches_made} {searches} "
             f"· Sicherheit: {r.confidence}")
    if r.searches_made > 1:
        stats += "  \nSuchanfragen: " + " → ".join(f"„{q}“" for q in r.queries)
    cited = [s for s in r.sources if s.id in r.source_ids] or r.sources
    return answer, stats, _sources_md(cited)


# ── UI ───────────────────────────────────────────────────────────────────────

def make_handler(run_simple: Callable, run_agent: Callable, limiter: UsageLimiter, max_chars: int = 500):
    """The function behind the button: validate → limit → run → render.
    run_simple / run_agent: question → AskResponse / AgentResponse (see service/main.py)."""

    def answer(question: str, mode: str, request: gr.Request):
        question = (question or "").strip()
        if not 3 <= len(question) <= max_chars:
            raise gr.Error(f"Bitte eine Frage mit 3 bis {max_chars} Zeichen eingeben.")
        refused = limiter.take(client_ip(request))
        if refused:
            raise gr.Error(refused)
        if MODES.get(mode) == "agent":
            return render_agent(run_agent(question))
        return render_simple(run_simple(question))

    return answer


def build_ui(run_simple: Callable, run_agent: Callable, limiter: UsageLimiter | None = None,
             max_chars: int = 500) -> gr.Blocks:
    limiter = limiter or UsageLimiter(per_ip=int(os.environ.get("UI_PER_IP_LIMIT", 20)),
                                      per_day=int(os.environ.get("UI_DAILY_LIMIT", 100)))
    answer = make_handler(run_simple, run_agent, limiter, max_chars)

    with gr.Blocks(title="German QA RAG") as ui:
        gr.Markdown(
            "# German QA RAG\n"
            "Fragen zu 3.014 Abschnitten der deutschen Wikipedia (GermanQuAD). "
            "Hybride Suche in Azure AI Search, Antwort von gpt-4.1-mini.  \n"
            "**Einfaches RAG**: eine Suche, dann die Antwort. **Agent**: entscheidet selbst, ob er noch einmal sucht, "
            "und belegt die Antwort mit einem Zitat."
        )
        question = gr.Textbox(label="Frage", placeholder=EXAMPLES[0], max_length=max_chars, lines=2)
        mode = gr.Radio(list(MODES), value="Einfaches RAG", label="Modus")
        ask = gr.Button("Fragen", variant="primary")
        out_answer = gr.Markdown(label="Antwort")
        out_stats = gr.Markdown()
        with gr.Accordion("Quellen", open=False):
            out_sources = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=question)
        gr.Markdown("<small>Demo mit Tageslimit. Die Antworten kommen nur aus den gefundenen Abschnitten; "
                    "die Wissensbasis ist klein, viele Fragen kann sie nicht beantworten.</small>")

        # api_visibility="private": not offered as a public API endpoint; the limiter applies either way.
        for trigger in (ask.click, question.submit):
            trigger(answer, inputs=[question, mode], outputs=[out_answer, out_stats, out_sources],
                    api_visibility="private")
    return ui
