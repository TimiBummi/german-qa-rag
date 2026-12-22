"""
Smoke test for the Azure setup: one embedding call + one RAG-style answer.

Auth is keyless: DefaultAzureCredential picks up `az login` locally and the
managed identity when running in Azure. No API key anywhere.

Usage:
    python scripts/azure_smoke_test.py
"""

import math
import os

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

token_provider = get_bearer_token_provider(
    DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
)
client = AzureOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    azure_ad_token_provider=token_provider,
)

QUESTION = "Wann wurde die Berliner Mauer gebaut?"
PASSAGES = [
    "Die Berliner Mauer wurde in der Nacht vom 12. auf den 13. August 1961 errichtet. "
    "Sie trennte West-Berlin vom Ostteil der Stadt und von der DDR.",
    "Der Kölner Dom ist eine römisch-katholische Kirche in Köln und gehört zu den "
    "größten Kathedralen im gotischen Baustil.",
]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# --- Embeddings: does the question land closer to the right passage? ---
emb = client.embeddings.create(
    model=os.environ["AZURE_EMBED_DEPLOYMENT"], input=[QUESTION, *PASSAGES]
)
q_vec, *p_vecs = [d.embedding for d in emb.data]
print(f"Embedding dim: {len(q_vec)}")
for passage, vec in zip(PASSAGES, p_vecs):
    print(f"  cos={cosine(q_vec, vec):.3f}  {passage[:50]}...")

# --- Generation: same instruction wording as the Mistral prompt ---
resp = client.chat.completions.create(
    model=os.environ["AZURE_CHAT_DEPLOYMENT"],
    temperature=0,  # gpt-5.4-mini: only allowed with reasoning_effort="none"
    reasoning_effort="none",
    max_completion_tokens=128,  # max_tokens is rejected by gpt-5.4-mini
    messages=[
        {
            "role": "user",
            "content": "Beantworte die folgende Frage auf Deutsch basierend auf dem gegebenen Text:\n\n"
            f"Text: {PASSAGES[0]}\n\nFrage: {QUESTION}",
        }
    ],
)
print(f"\nQuestion: {QUESTION}")
print(f"Answer:   {resp.choices[0].message.content}")
print(f"Tokens:   {resp.usage.prompt_tokens} in / {resp.usage.completion_tokens} out")
