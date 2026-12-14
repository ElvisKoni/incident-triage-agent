# Deploy to Azure Container Apps

Needs the Azure CLI (`az`) and an Azure account (the free account is enough for a demo).

```bash
az login
az extension add --name containerapp --upgrade

# 1. Build from source and deploy (creates the resource group, registry and environment)
az containerapp up \
  --name incident-triage-agent \
  --resource-group rg-incident-triage \
  --location westeurope \
  --source . \
  --ingress external \
  --target-port 8000

# 2. Store the API key as a secret and expose it to the app
az containerapp secret set -n incident-triage-agent -g rg-incident-triage \
  --secrets gemini-key=<YOUR_GEMINI_API_KEY>
az containerapp update -n incident-triage-agent -g rg-incident-triage \
  --set-env-vars LLM_PROVIDER=gemini GEMINI_API_KEY=secretref:gemini-key

# 3. Get the public URL
az containerapp show -n incident-triage-agent -g rg-incident-triage \
  --query properties.configuration.ingress.fqdn -o tsv
```

Test it:

```bash
curl https://<FQDN>/health
curl -X POST https://<FQDN>/triage -H "Content-Type: application/json" \
  -d '{"text": "Card payments are failing for all customers since 14:20."}'
```

Interactive API docs: `https://<FQDN>/docs`.

Tickets are stored inside the container (`/data/tickets.json`) and are lost on restart; this is a demo stand-in for Jira.

To avoid costs after the demo: `az group delete -n rg-incident-triage`.
