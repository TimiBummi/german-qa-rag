"""Backend selection and settings via environment variables (or `.env`).

    EMBEDDER=sbert|azure   STORE=chroma|azure_search   GENERATOR=mistral|azure
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embedder: Literal["sbert", "azure"] = "sbert"
    store: Literal["chroma", "azure_search"] = "chroma"
    generator: Literal["mistral", "azure"] = "mistral"
    top_k: int = 3

    # Local stack
    sbert_model: str = "paraphrase-multilingual-mpnet-base-v2"
    chroma_path: str = "./chroma_db"
    mistral_adapter: str | None = None

    # Azure (keyless: no key fields on purpose)
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_embed_deployment: str = "text-embedding-3-small"
    azure_chat_deployment: str = "gpt-4.1-mini"
    prompt_variant: Literal["A", "B"] = "A"  # see qa/prompts.py
    max_answer_tokens: int = 256
    azure_search_endpoint: str | None = None
    azure_search_index: str = "germanquad-te3small"  # vectors from text-embedding-3-small
    search_mode: Literal["vector", "text", "hybrid"] = "hybrid"
