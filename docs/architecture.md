# SafeRoute AI — Architecture

## Target folder structure

We build this gradually. Only `api/` and `docs/` exist so far.

```
saferoute-ai/
├── CLAUDE.md, README.md, docker-compose.yml, .env.example
├── docs/        architecture.md, decisions.md, learning-log.md, benchmarks.md
├── api/         FastAPI gateway: pyproject.toml, saferoute/ (main.py, config.py, providers/, routing/, cache/, guardrails/, telemetry/, db/), tests/
├── redteam/     LangGraph attacker agent + attack dataset
├── evals/       eval runner, golden sets, judge prompts
├── demo-app/    LangChain support bot pointed at SafeRoute
├── dashboard/   Next.js + shadcn/ui + Recharts
├── benchmarks/  1,000-query set, load test scripts, results
└── .github/workflows/  tests.yml, eval-gate.yml
```
