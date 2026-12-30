# IT Incident Triage Agent

An AI agent that does the first job of a service desk analyst: it reads an incident as the user wrote it, investigates with tools, and decides **what it is, how urgent it is, who should fix it and what they should do first**. Confident decisions become a ticket; vague or uncertain ones go to a person with a clarifying question.

> All data in this repository is fictional. "Demo Corp" is not a real company.

## Why

In production support most time is lost before anyone starts fixing: the ticket lands with the wrong team, the priority is a guess, and nobody has looked at the logs or at the last time the same thing happened. This agent does that first investigation in seconds and leaves a ticket with evidence.

## How it works

```mermaid
flowchart LR
    U[Incident text] --> A[Agent loop<br/>Gemini, Claude or local Ollama]
    A -- tool calls --> T1[search_past_incidents<br/>RAG over past incidents]
    A -- tool calls --> T2[search_logs]
    A -- tool calls --> T3[get_service_info<br/>owner team, dependencies]
    A -- tool calls --> T4[list_services]
    A --> S[submit_triage<br/>validated with Pydantic]
    S -->|confidence >= 0.6| K[create ticket]
    S -->|confidence < 0.6 or unknown service| H[human review +<br/>clarifying question]
```

1. The model gets the incident and a system prompt with category and priority rules ([prompts/v1.md](prompts/v1.md)).
2. It calls read-only tools as many times as it needs (up to 8 steps): similar past incidents with their root cause and resolution (TF-IDF retrieval), today's logs filtered by service, keyword or level, and the team that owns a service.
3. It must finish by calling `submit_triage`, whose arguments are validated against the `Triage` schema ([app/schema.py](app/schema.py)). An invalid decision is sent back to the model with the errors to fix.
4. **The code, not the model, decides what happens next**: a ticket is created only when confidence is at least 0.6 and the service is known. Otherwise the case goes to a person.

Each decision carries the evidence it is based on (log lines, past incident IDs), so a person can check it.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env              # add GEMINI_API_KEY (free at aistudio.google.com)

# or run fully local and free with Ollama: LLM_PROVIDER=ollama, AGENT_MODEL=qwen3:8b

uvicorn app.api:app --reload      # API docs at http://localhost:8000/docs
pytest                            # offline tests, no API key needed
python -m evals.run_eval --runs 3 --note "first run"
```

Example request and a shortened response (illustrative; run it to see the agent's own output):

```bash
curl -X POST localhost:8000/triage -H "Content-Type: application/json" \
  -d '{"text": "Since 10:05 no branch gets a credit decision, all loans stay Pending decision."}'
```

```json
{
  "status": "ticket_created",
  "ticket_id": "OPS-0001",
  "triage": {
    "service": "credit-scoring-api",
    "category": "Integration",
    "priority": "P1",
    "assigned_team": "Decisioning Team",
    "likely_root_cause": "The TLS certificate of credit-scoring-api expired at 10:05, so the Pega connector calls fail.",
    "next_steps": ["Renew the certificate", "Restart the connector", "Resubmit the queued applications"],
    "evidence": ["10:05:01 credit-scoring-api ERROR SSL handshake failed ... certificate has expired", "INC-1001"],
    "confidence": 0.9
  },
  "steps": ["search_past_incidents(...)", "search_logs(...)", "get_service_info(...)", "submit_triage", "create_ticket -> OPS-0001"]
}
```

## Run with Docker (agent + n8n)

```bash
docker compose up --build
```

- Agent API: http://localhost:8000/docs
- n8n: http://localhost:5678. Import [n8n/incident-intake-workflow.json](n8n/incident-intake-workflow.json).

The n8n workflow automates the intake process around the agent: a webhook (or an email trigger) receives the incident, calls the agent, sends low-confidence cases to the service desk for review, alerts the on-call team for P1 incidents and replies to the reporter with the ticket number.

Deploy to Azure Container Apps: see [deploy/azure.md](deploy/azure.md).

## Evaluation

[evals/cases.json](evals/cases.json) holds 15 labelled incidents: 13 with the expected category, priority and acceptable team(s), and 2 deliberately vague reports that should go to a person. Because LLM output varies, each case is run several times and the average and range are reported. Every run appends a row to [evals/results.md](evals/results.md).

| Check | What it measures |
|---|---|
| category | Application / Integration / Database / Access / Infrastructure |
| priority | P1-P4 against the rules in the prompt |
| team | assigned to a team that can actually fix it (the owner of the root cause, not only of the symptom) |
| human_review | vague cases are escalated, clear cases are not |

On the free Gemini tier (20 requests per model per day) the eval can be run in parts with `--only E01,E02,...`; every finished case is saved, and `python -m evals.summarize` scores the newest result of each case together.

Results: see [evals/results.md](evals/results.md).

## Run on Kubernetes

The `k8s/` folder deploys the agent with a Deployment (health probes, resource limits, non-root user), a Service, a ConfigMap for settings, a Secret for the API key and a volume for tickets. Locally with [kind](https://kind.sigs.k8s.io/):

```bash
kind create cluster --name triage
docker build -t incident-triage-agent:latest .
kind load docker-image incident-triage-agent:latest --name triage
kubectl apply -k k8s
kubectl -n incident-triage create secret generic incident-triage-secrets --from-literal=GEMINI_API_KEY=your-key
kubectl -n incident-triage rollout restart deployment/incident-triage-agent
kubectl -n incident-triage port-forward service/incident-triage-agent 8080:80
```

Then open http://localhost:8080/docs. CI runs the same deployment on a fresh kind cluster on every push and checks `/health` and `/tickets` through the Service.

## Project structure

```
app/
  agent.py      agent loop, escalation rule, ticket creation
  llm.py        Gemini and Claude providers (tool calling)
  tools.py      RAG search, log search, service owners, mock ticketing
  schema.py     Pydantic models (the submit_triage tool schema)
  api.py        FastAPI: POST /triage, GET /tickets, GET /health
  data/         fictional services, past incidents and logs
prompts/        system prompt versions
evals/          labelled cases and the evaluation runner
tests/          offline tests with a scripted fake model
n8n/            intake workflow
k8s/            Kubernetes manifests (kubectl apply -k k8s)
deploy/         Azure Container Apps guide
```

## Limitations and next steps

- Retrieval uses TF-IDF over 18 past incidents; with a larger knowledge base it should move to embeddings and a vector store.
- Logs and tickets are local files standing in for a log platform and Jira.
- Next: an LLM-graded check of root-cause quality, more eval cases, and a Jira connector.
