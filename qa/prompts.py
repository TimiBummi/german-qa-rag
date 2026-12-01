"""Chat prompts for the Azure generator.

Variant A ("fair"): exactly the wording Mistral was trained and evaluated with
    (model/load_model.py::build_prompt), just as a chat message instead of [INST] tags.
Variant B ("extractive"): asks for the shortest answer span. Token F1 / EM punish full
    sentences, so A vs. B shows how much of a score is answer style rather than knowledge.

Without RAG the context is empty, same as the Mistral no-RAG configs ("Text: " stays in).
"""

from typing import Literal

PromptVariant = Literal["A", "B"]

INSTRUCTION = "Beantworte die folgende Frage auf Deutsch basierend auf dem gegebenen Text:"

EXTRACTIVE_SYSTEM = (
    "Du beantwortest Fragen zu einem gegebenen Text. Antworte ausschließlich mit der kürzesten "
    "Textstelle aus dem Text, die die Frage beantwortet: kein ganzer Satz, keine Erklärung, "
    "kein Satzzeichen am Ende."
)


def user_message(question: str, context: str) -> str:
    """Same layout as the Mistral prompt, minus the [INST] tags."""
    return f"{INSTRUCTION}\n\nText: {context}\n\nFrage: {question}"


def build_messages(question: str, context: str = "", variant: PromptVariant = "A") -> list[dict]:
    messages = [{"role": "user", "content": user_message(question, context)}]
    if variant == "B":
        messages.insert(0, {"role": "system", "content": EXTRACTIVE_SYSTEM})
    elif variant != "A":
        raise ValueError(f"Unknown prompt variant: {variant!r}")
    return messages
