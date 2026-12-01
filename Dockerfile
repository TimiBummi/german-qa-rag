# API container: FastAPI + the qa package. Everything heavy runs on Azure, so the image stays small
# (no torch, no models, no index) → fast pulls and short cold starts on Container Apps.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY service/requirements.txt service/requirements.txt
RUN pip install -r service/requirements.txt

COPY qa/ qa/
COPY service/ service/

# Defaults for the all-Azure pipeline; endpoints, API_KEY and the App Insights connection string come
# from the Container App's environment variables / secrets.
ENV EMBEDDER=azure STORE=azure_search GENERATOR=azure SEARCH_MODE=hybrid PROMPT_VARIANT=A

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
