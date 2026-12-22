// Whole Azure side of german-qa-rag in one file. Deploys into an existing resource group:
//
//   az group create -n german-qa -l germanywestcentral
//   az deployment group create -g german-qa -f infra/main.bicep -p infra/main.bicepparam
//
// What this file does NOT do (data plane / outside Azure):
//   - the search index and its 3,014 passages → scripts/build_search_index.py afterwards
//   - the container image → built by GitHub Actions, stored on ghcr.io
//
// Cost guard (pay-as-you-go has no spending cap, so the worst case is limited by design, target ≈ $5/month):
//   1. limits here: UI questions per day, TPM per model, Log Analytics daily cap, smallest container, max 1 replica
//   2. a budget on this resource group with mail alerts (below); a broader one on the billing account is set in the portal
//   3. delete the resource group when the demo isn't needed (infra/teardown.sh); redeploy = infra/deploy.sh
//
// Order: Bicep derives it from references. Example: the role assignments use app.identity.principalId,
// so they wait for the Container App; Log Analytics and Foundry don't depend on each other and deploy in parallel.

targetScope = 'resourceGroup'

// ── Parameters ───────────────────────────────────────────────────────────────

@description('Region for everything except AI Search.')
param location string = resourceGroup().location

@description('AI Search Free had no capacity in Germany West Central (Day 4) → Sweden Central, still EU.')
param searchLocation string = 'swedencentral'

@description('Foundry resource name = its custom subdomain → globally unique.')
param foundryName string = 'german-qa'

@description('Globally unique (<name>.search.windows.net).')
param searchName string = 'ai-search-german-qa'

param logName string = 'log-german-qa'
param appInsightsName string = 'appi-german-qa'
param environmentName string = 'cae-german-qa'
param appName string = 'german-qa-api'

@description('Image tag = commit SHA from GitHub Actions (immutable, so you know which code runs).')
param imageTag string

param imageRepository string = 'ghcr.io/timibummi/german-qa-rag'

@secure()
@description('Key for our own /ask endpoints. Passed at deploy time, never stored in a file or the deployment history.')
param apiKey string

@description('Your Entra object id (az ad signed-in-user show --query id -o tsv) → roles to run the eval + index script. Empty = skip.')
param developerPrincipalId string = ''

@description('Tokens per minute in thousands, per model. Ceiling per minute, not per month: 10k TPM fully used ≈ $100+/month. 0 = skip that deployment (no quota yet); the app then deploys, but answers fail until the model exists.')
param chatCapacity int = 10
param embedCapacity int = 10

@description('Questions via the public UI per day in total. This is what really caps the token bill: with gpt-5.4-mini (agent ≈ $0.0018/question) 50/day ≈ $2.70/month worst case.')
param uiDailyLimit int = 50
param uiPerIpLimit int = 20

@description('Log Analytics ingestion per day. Hard cap: ingestion stops when reached (we produce a few MB/day).')
param logDailyCapGb string = '0.1'

@description('Monthly budget for this resource group, alerts only (Azure never stops anything because of a budget).')
param budgetAmount int = 5

@description('Where budget alerts go. Empty = no budget. Passed via environment variable, not committed.')
param budgetEmail string = ''

@description('Budgets start on the first of a month.')
param budgetStart string = '${utcNow('yyyy-MM')}-01'

// ── Foundry: resource, project, model deployments ────────────────────────────

resource foundry 'Microsoft.CognitiveServices/accounts@2025-06-01' = {
  name: foundryName
  location: location
  kind: 'AIServices'
  sku: { name: 'S0' }
  identity: { type: 'SystemAssigned' }
  properties: {
    customSubDomainName: foundryName // endpoint https://<name>.cognitiveservices.azure.com/; needed for Entra auth
    allowProjectManagement: true // Foundry projects (used by the judge eval upload)
    publicNetworkAccess: 'Enabled'
    disableLocalAuth: true // keyless only: API keys are switched off
  }
}

resource project 'Microsoft.CognitiveServices/accounts/projects@2025-06-01' = {
  parent: foundry
  name: '${foundryName}-proj'
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {}
}

// gpt-4.1-mini (used for the Day 1–6 evals) is "Legacy" now: no new DataZoneStandard quota on this subscription
// since the pay-as-you-go upgrade. gpt-5.4-mini is GA, has EU data-zone quota and is supported until 09/2027.
var chatModel = 'gpt-5.4-mini'
var chatVersion = '2026-03-17'
var embedModel = 'text-embedding-3-small'

// Models with capacity 0 are left out: lets the rest deploy while a model has no quota yet
// (the portal's quota request page needs an existing account).
var models = filter([
  { name: chatModel, version: chatVersion, capacity: chatCapacity, upgrade: 'OnceCurrentVersionExpired' }
  { name: embedModel, version: '1', capacity: embedCapacity, upgrade: 'OnceNewDefaultVersionAvailable' }
], m => m.capacity > 0)

// One after the other: parallel deployment changes on the same account fail with a conflict.
@batchSize(1)
resource deployments 'Microsoft.CognitiveServices/accounts/deployments@2025-06-01' = [for m in models: {
  parent: foundry
  name: m.name
  // Explicit, because nothing in here references the project: without it Bicep runs both in parallel and the
  // account rejects the second change with RequestConflict (seen on the first fresh deploy, 22.12.2026).
  dependsOn: [project]
  sku: {
    name: 'DataZoneStandard' // processed within the EU data zone
    capacity: m.capacity
  }
  properties: {
    model: { format: 'OpenAI', name: m.name, version: m.version }
    versionUpgradeOption: m.upgrade
    raiPolicyName: 'Microsoft.DefaultV2'
  }
}]

// ── AI Search ────────────────────────────────────────────────────────────────

resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: searchName
  location: searchLocation
  sku: { name: 'free' } // 1 per subscription, 50 MB, 3 indexes
  properties: {
    replicaCount: 1
    partitionCount: 1
    hostingMode: 'default'
    publicNetworkAccess: 'enabled'
    disableLocalAuth: true // keyless only (the portal setup had "Both")
    semanticSearch: 'free'
  }
}

// ── Monitoring ───────────────────────────────────────────────────────────────

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: logName
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
    workspaceCapping: { dailyQuotaGb: json(logDailyCapGb) }
  }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: appInsightsName
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logs.id // classic (workspace-less) App Insights is retired
    IngestionMode: 'LogAnalytics'
  }
}

// ── Container Apps ───────────────────────────────────────────────────────────

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: environmentName
  location: location
  properties: {
    // Logs go through a diagnostic setting (below), not via the workspace's shared key.
    appLogsConfiguration: { destination: 'azure-monitor' }
    workloadProfiles: [{ name: 'Consumption', workloadProfileType: 'Consumption' }]
  }
}

// Without this, "azure-monitor" sends the console logs nowhere (Day 5 gotcha).
resource environmentLogs 'Microsoft.Insights/diagnosticSettings@2021-05-01-preview' = {
  name: 'logs'
  scope: environment
  properties: {
    workspaceId: logs.id
    logs: [
      { category: 'ContainerAppConsoleLogs', enabled: true }
      { category: 'ContainerAppSystemLogs', enabled: true }
    ]
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: { type: 'SystemAssigned' } // → app.identity.principalId exists once the app is created
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
      }
      secrets: [{ name: 'api-key', value: apiKey }]
      // ghcr.io package is public → no registry credentials needed
    }
    template: {
      containers: [
        {
          name: 'api'
          image: '${imageRepository}:${imageTag}'
          // Smallest size: the app needs ~200 MB with Gradio. Halves the cost if something keeps the replica awake.
          resources: { cpu: json('0.25'), memory: '0.5Gi' }
          env: [
            { name: 'API_KEY', secretRef: 'api-key' }
            { name: 'AZURE_OPENAI_ENDPOINT', value: foundry.properties.endpoint }
            { name: 'AZURE_SEARCH_ENDPOINT', value: 'https://${search.name}.search.windows.net' }
            { name: 'AZURE_CHAT_DEPLOYMENT', value: chatModel } // deployment name = model name
            { name: 'AZURE_EMBED_DEPLOYMENT', value: embedModel }
            // Not a secret: an ingestion address. Who may *read* the data is controlled by RBAC.
            { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', value: appInsights.properties.ConnectionString }
            { name: 'UI_DAILY_LIMIT', value: string(uiDailyLimit) }
            { name: 'UI_PER_IP_LIMIT', value: string(uiPerIpLimit) }
          ]
        }
      ]
      scale: {
        minReplicas: 0 // scale to zero: ~€0 when idle, cold start on the first request
        maxReplicas: 1 // cost ceiling + one in-memory rate limit counter for the UI
      }
    }
  }
}

// ── Role assignments (keyless) ───────────────────────────────────────────────
// A role assignment = who (principalId) + what (role definition) + where (scope).
// Its name must be a GUID that stays the same on every deploy → guid() of those three. Redeploying is a no-op.

var roles = {
  openAiUser: '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd' // Cognitive Services OpenAI User: call deployments
  foundryUser: '53ca6127-db72-4b80-b1b0-d745d6d5456d' // Foundry User (formerly Azure AI User): project data, eval upload
  searchReader: '1407120a-92aa-4202-b7e9-c0e197c71c8f' // Search Index Data Reader: query
  searchContributor: '8ebe5a00-799e-43f5-93ac-243d3dce84a7' // Search Index Data Contributor: upload documents
}

// The app gets only what it needs (least privilege): call the models, read the index.
resource appOpenAi 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(foundry.id, app.id, roles.openAiUser)
  scope: foundry
  properties: {
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.openAiUser)
  }
}

resource appSearch 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(search.id, app.id, roles.searchReader)
  scope: search
  properties: {
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.searchReader)
  }
}

// You (from the laptop): run the eval, build the index. Creating the index itself is covered by Owner/Contributor.
resource devOpenAi 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(developerPrincipalId)) {
  name: guid(foundry.id, developerPrincipalId, roles.openAiUser)
  scope: foundry
  properties: {
    principalId: developerPrincipalId
    principalType: 'User'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.openAiUser)
  }
}

resource devFoundry 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(developerPrincipalId)) {
  name: guid(foundry.id, developerPrincipalId, roles.foundryUser)
  scope: foundry
  properties: {
    principalId: developerPrincipalId
    principalType: 'User'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.foundryUser)
  }
}

resource devSearch 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(developerPrincipalId)) {
  name: guid(search.id, developerPrincipalId, roles.searchContributor)
  scope: search
  properties: {
    principalId: developerPrincipalId
    principalType: 'User'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.searchContributor)
  }
}

// ── Budget ───────────────────────────────────────────────────────────────────
// Scope = this resource group: deleted together with it. Mails at 50 / 80 / 100 % of actual cost and when the
// forecast for the month passes 100 %. Cost data lags up to a day, so this is a warning, not a brake.

resource budget 'Microsoft.Consumption/budgets@2023-05-01' = if (!empty(budgetEmail)) {
  name: 'budget-${resourceGroup().name}'
  properties: {
    category: 'Cost'
    amount: budgetAmount
    timeGrain: 'Monthly'
    timePeriod: { startDate: budgetStart }
    notifications: {
      actual50: { enabled: true, operator: 'GreaterThan', threshold: 50, thresholdType: 'Actual', contactEmails: [budgetEmail] }
      actual80: { enabled: true, operator: 'GreaterThan', threshold: 80, thresholdType: 'Actual', contactEmails: [budgetEmail] }
      actual100: { enabled: true, operator: 'GreaterThan', threshold: 100, thresholdType: 'Actual', contactEmails: [budgetEmail] }
      forecast100: { enabled: true, operator: 'GreaterThan', threshold: 100, thresholdType: 'Forecasted', contactEmails: [budgetEmail] }
    }
  }
}

// ── Outputs: what goes into .env afterwards ──────────────────────────────────

output appUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
output AZURE_OPENAI_ENDPOINT string = foundry.properties.endpoint
output AZURE_SEARCH_ENDPOINT string = 'https://${search.name}.search.windows.net'
output projectName string = project.name
