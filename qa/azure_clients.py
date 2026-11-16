"""Keyless Azure OpenAI client.

DefaultAzureCredential uses `az login` locally and the managed identity in Azure,
so there is no API key anywhere in code or config.
"""

from qa.config import Settings


def make_openai_client(settings: Settings, max_retries: int = 8):
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    from openai import AzureOpenAI

    if not settings.azure_openai_endpoint:
        raise ValueError("AZURE_OPENAI_ENDPOINT is not set (see .env)")
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    # max_retries: the SDK backs off on 429s, which we hit when bulk-embedding the index.
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_version=settings.azure_openai_api_version,
        azure_ad_token_provider=token_provider,
        max_retries=max_retries,
    )
