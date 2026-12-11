# Healthcare Graph RAG Platform

An enterprise-grade Healthcare Graph RAG platform using LangChain and LangGraph with multi-agent SRE, Observability, Red Teaming, and Azure deployment.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Healthcare Graph RAG Platform                  │
├─────────────┬──────────────┬──────────────┬────────────────────┤
│  Graph RAG  │  Multi-Agent │  MCP Server  │   FastAPI Layer    │
│   Engine    │  Orchestrator│  Clinical    │   REST + WS API    │
│  (Neo4j +   │  (LangGraph) │  Tools       │   HIPAA Audit      │
│  LangChain) │              │              │   Middleware        │
├─────────────┴──────────────┴──────────────┴────────────────────┤
│              Healthcare Domain Modules                           │
│  Drug Interactions │ ICD-10/CPT │ Prior Auth │ HIPAA/DISHA     │
├────────────────────────────────────────────────────────────────┤
│              Autonomous Governance Agents                        │
│  Observability │ SRE │ Root Cause Analysis │ Red Team          │
├────────────────────────────────────────────────────────────────┤
│              Infrastructure & Deployment                         │
│  Azure Container Apps │ Docker │ Prometheus │ Grafana │ k6     │
└────────────────────────────────────────────────────────────────┘
```

## Key Features

- **Graph RAG**: Multi-hop reasoning across clinical policies using Neo4j knowledge graph
- **LangGraph Orchestration**: Stateful multi-agent workflows for complex clinical queries
- **MCP Integration**: Model Context Protocol server with custom clinical tools
- **HIPAA/DISHA Compliance**: Built-in audit logging and PHI redaction middleware
- **Drug Interaction Checking**: Real-time contraindication matrix traversal
- **Autonomous SRE Agents**: Self-healing observability with anomaly detection
- **Red Team Module**: Adversarial testing for prompt injection and data leakage
- **Token Optimization**: Semantic caching and context compression pipeline
- **Load Testing**: k6 and JMeter scripts for 10k+ concurrent users
- **Azure Deployment**: Container Apps with auto-scaling and Key Vault integration

## Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- Neo4j 5.x
- Azure CLI (for deployment)

### Local Development

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/healthcare-graph-rag.git
cd healthcare-graph-rag

# Set up environment
cp .env.example .env
# Edit .env with your credentials

# Install dependencies
pip install -e ".[dev]"

# Start infrastructure
docker-compose up -d neo4j redis prometheus grafana

# Seed the knowledge graph
python data/seed_graph.py

# Start the API server
uvicorn src.api.main:app --reload --port 8000
```

### Docker Deployment

```bash
docker-compose up -d
```

API available at: http://localhost:8000
API Docs: http://localhost:8000/docs
Grafana: http://localhost:3000
Neo4j Browser: http://localhost:7474

## Project Structure

```
healthcare-graph-rag/
├── src/
│   ├── core/           # Graph RAG engine + knowledge graph
│   ├── agents/         # LangGraph multi-agent orchestration
│   ├── healthcare/     # Domain modules (drugs, ICD-10, HIPAA)
│   ├── mcp/            # MCP server + clinical tools
│   ├── api/            # FastAPI application
│   ├── optimization/   # Token optimization pipeline
│   └── monitoring/     # Metrics + alerting
├── data/               # Sample healthcare data + graph seeder
├── tests/              # Unit + integration tests
├── load_tests/         # k6 + JMeter scripts
├── deployment/         # Docker + Azure + K8s configs
└── monitoring/         # Prometheus + Grafana configs
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/clinical/query` | Multi-hop clinical query |
| POST | `/api/v1/clinical/drug-interaction` | Drug interaction check |
| POST | `/api/v1/compliance/hipaa-check` | HIPAA compliance validation |
| POST | `/api/v1/compliance/prior-auth` | Prior authorization lookup |
| GET  | `/api/v1/health` | Health check |
| GET  | `/metrics` | Prometheus metrics |

## Agents

| Agent | Role |
|-------|------|
| **Orchestrator** | Routes queries to specialist agents via LangGraph |
| **Clinical RAG** | Graph-based multi-hop retrieval |
| **Observability** | Monitors latency, error rates, token usage |
| **SRE** | Self-healing: circuit breakers, retries, fallbacks |
| **RCA** | Root cause analysis on failures using trace data |
| **Red Team** | Adversarial testing: prompt injection, PHI leakage |

## Load Testing

```bash
# k6 load test
k6 run load_tests/k6_script.js

# JMeter
jmeter -n -t load_tests/jmeter_plan.jmx -l results.jtl
```

## Azure Deployment

```bash
cd deployment/azure
az login
./deploy.sh --resource-group healthcare-rag-rg --location eastus
```

## Environment Variables

See `.env.example` for all required configuration.

## License

MIT
