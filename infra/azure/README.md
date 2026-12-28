# Azure Deployment Blueprint (Container Apps)

This folder defines a minimal, secret-free **Azure Container Apps** deployment for the Self-Healing ML Platform (`api` + `healer`), managed via [`.github/workflows/cd-azure.yml`](../../.github/workflows/cd-azure.yml).

## Architecture

- **Azure Container Registry (`acr`)**: stores immutable images tagged with the Git commit SHA (`adminUserEnabled: false`, pulled via managed identity).
- **Log Analytics Workspace**: centralized structured logs for both apps (`30` days retention).
- **Container App `api`**: external HTTPS ingress on port `8000`, `/health` liveness probe, `/ready` readiness probe, auto-scale `1..3` replicas.
- **Container App `healer`**: internal ingress on port `9100` (metrics only), single replica (`min=1, max=1`) to avoid competing remediation loops.

## Required GitHub Configuration (OIDC, no static keys)

Enable deployment by setting repository variable `AZURE_ENABLED=true` and configuring:

| Type | Name | Purpose |
|---|---|---|
| Secret | `AZURE_CLIENT_ID` | Federated identity client ID |
| Secret | `AZURE_TENANT_ID` | Entra ID tenant ID |
| Secret | `AZURE_SUBSCRIPTION_ID` | Target Azure subscription ID |
| Variable | `AZURE_RESOURCE_GROUP` | Resource group name |
| Variable | `AZURE_ACR_NAME` | Azure Container Registry name |
| Variable | `AZURE_API_APP` | Container App name for `api` |
| Variable | `AZURE_HEALER_APP` | Container App name for `healer` |

## Manual Provisioning

```bash
az group create --name rg-selfhealing-dev --location eastus

az deployment group create \
  --resource-group rg-selfhealing-dev \
  --template-file infra/azure/main.bicep \
  --parameters imageTag=<git-sha> \
               mlflowTrackingUri=https://<mlflow-host> \
               prometheusUrl=https://<prometheus-host> \
               adminToken=<secret>
```
