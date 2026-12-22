#!/usr/bin/env bash
# Delete everything → $0/month. Redeploy later with infra/deploy.sh.
#
#   infra/teardown.sh german-qa      # the resource group name, typed out as confirmation
#
# Deleted Foundry (Cognitive Services) accounts are soft-deleted and keep their name reserved for 48 h.
# Purging frees the name, so the next deploy can reuse it.
set -euo pipefail

RG=${1:?usage: infra/teardown.sh <resource-group-name>}
LOCATION=${LOCATION:-germanywestcentral}
FOUNDRY=${FOUNDRY:-german-qa}
export MSYS_NO_PATHCONV=1
command -v az >/dev/null || export PATH="$PATH:/c/Program Files/Microsoft SDKs/Azure/CLI2/wbin"

# Rerun-safe: the deletion runs in Azure, so it continues even if this script is interrupted.
if [ "$(az group exists -n "$RG")" = "true" ]; then
  echo "== deleting resource group $RG (takes a few minutes)"
  az group delete -n "$RG" --yes
fi

echo "== purging soft-deleted Foundry account $FOUNDRY"
az cognitiveservices account purge -l "$LOCATION" -g "$RG" -n "$FOUNDRY" \
  || echo "   nothing to purge (or already purged)"

echo "Done. Left over on purpose: the budget on the billing account."
