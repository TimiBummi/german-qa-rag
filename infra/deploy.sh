#!/usr/bin/env bash
# Whole system from scratch (or update in place): resource group → Bicep → search index → smoke test.
#
#   IMAGE_TAG=<commit sha with a green image build> infra/deploy.sh
#
# Run from the german-qa-rag folder in Git Bash, logged in with `az login`.
# Reads SERVICE_API_KEY and BUDGET_EMAIL from .env (gitignored).
set -euo pipefail

RG=${RG:-german-qa}
LOCATION=${LOCATION:-germanywestcentral}
PYTHON=${PYTHON:-.venv/Scripts/python.exe}
export MSYS_NO_PATHCONV=1  # Git Bash would otherwise rewrite /subscriptions/... paths
command -v az >/dev/null || export PATH="$PATH:/c/Program Files/Microsoft SDKs/Azure/CLI2/wbin"

: "${IMAGE_TAG:?set IMAGE_TAG to a commit SHA whose image build is green}"
set -a; source .env; set +a
: "${SERVICE_API_KEY:?missing in .env}"
export IMAGE_TAG
export DEVELOPER_PRINCIPAL_ID=$(az ad signed-in-user show --query id -o tsv)

echo "== 1/4 resource group $RG ($LOCATION)"
az group create -n "$RG" -l "$LOCATION" -o none

echo "== 2/4 Bicep (takes ~5–10 min on a fresh group)"
az deployment group create -g "$RG" -n main -f infra/main.bicep -p infra/main.bicepparam \
  --query properties.outputs -o json > infra/outputs.json
APP_URL=$("$PYTHON" -c "import json; print(json.load(open('infra/outputs.json'))['appUrl']['value'])")
echo "   app: $APP_URL"

echo "== 3/4 search index (role assignments can take a few minutes to apply → retries)"
for i in 1 2 3 4 5 6 7 8 9 10; do
  if "$PYTHON" scripts/build_search_index.py; then break; fi
  [ "$i" = 10 ] && { echo "index build failed"; exit 1; }
  echo "   retry in 30 s ($i/10)"; sleep 30
done

echo "== 4/4 smoke test"
"$PYTHON" - "$APP_URL" <<'EOF'
import os, sys, time
import httpx
url = sys.argv[1]
t0 = time.perf_counter()
print("   /health", httpx.get(f"{url}/health", timeout=120).status_code, f"{time.perf_counter() - t0:.1f} s (cold start)")
print("   /ask without key", httpx.post(f"{url}/ask", json={"question": "Wo steht der Testturm?"}, timeout=60).status_code)
r = httpx.post(f"{url}/ask", json={"question": "Wie hoch ist der Testturm in Rottweil?"},
               headers={"X-API-Key": os.environ["SERVICE_API_KEY"]}, timeout=120)
try:
    answer = r.json().get("answer", r.text)
except ValueError:
    answer = r.text
print("   /ask with key", r.status_code, answer[:120], "(expected to fail while CHAT_CAPACITY=0)" if os.environ.get("CHAT_CAPACITY") == "0" else "")
print("   /ui/", httpx.get(f"{url}/ui/", timeout=60).status_code)
EOF
echo "Done: $APP_URL"
