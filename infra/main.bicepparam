// Parameter values for main.bicep. No secrets in here: they are read from environment variables at deploy time.
//
//   export SERVICE_API_KEY=...                                   # from .env
//   export IMAGE_TAG=$(git rev-parse HEAD)                       # a commit whose image build is green
//   export DEVELOPER_PRINCIPAL_ID=$(az ad signed-in-user show --query id -o tsv)
//   export BUDGET_EMAIL=...                                      # from .env (kept out of the public repo)
//   az deployment group create -g german-qa -f infra/main.bicep -p infra/main.bicepparam

using './main.bicep'

param imageTag = readEnvironmentVariable('IMAGE_TAG')
param apiKey = readEnvironmentVariable('SERVICE_API_KEY')
param developerPrincipalId = readEnvironmentVariable('DEVELOPER_PRINCIPAL_ID', '')
param budgetEmail = readEnvironmentVariable('BUDGET_EMAIL', '')
param chatCapacity = int(readEnvironmentVariable('CHAT_CAPACITY', '10')) // CHAT_CAPACITY=0 → no chat deployment (no quota yet)
