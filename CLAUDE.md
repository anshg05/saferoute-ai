# SafeRoute AI (saferoute-ai)
Open-source, OpenAI-compatible control layer between AI apps and LLM 
providers:
routing, caching, fallback, cost/latency telemetry, guardrails, red-teaming, 
eval gates, dashboard.
Full plan: docs/architecture.md and docs/decisions.md


## About me
I'm Ansh, learning while building. I don't write code independently yet.
- Before writing code for a new concept, explain it in 3-6 plain lines and say why we chose this design.
- After each step, summarise what changed and add 2-3 lines to docs/learning-log.md.
- Ask me before adding any new dependency, and say why it is needed.


## Stack
Python 3.12 + uv, FastAPI, Pydantic v2, OpenAI SDK 
(Groq/Gemini/OpenRouter/Ollama via OpenAI-compatible endpoints),
Anthropic SDK, Redis, PostgreSQL + pgvector, FastEmbed, Presidio, LangGraph 
(redteam/), LangChain (demo-app/ only),
pytest, Docker Compose, GitHub Actions, Next.js + TypeScript + Tailwind + 
shadcn/ui + Recharts (dashboard/).


## Commands
- Run everything: docker compose up --build
- API tests: cd api && uv run pytest
- Lint/format: cd api && uv run ruff check . && uv run ruff format .
- Dashboard: cd dashboard && npm run dev


## Rules
- Small steps. One feature per branch and pull request; commit after each working step.
- Every new module gets tests. Run tests before saying a step is done.
- Type hints everywhere; Pydantic models at API boundaries.
- Never hardcode secrets. Read config from environment via config.py; update .env.example when adding a variable.
- The public API must stay OpenAI-compatible (/v1/chat/completions, same request/response shape, streaming).
- Build core logic ourselves (routing, caching, guardrails, evals). Do not add LiteLLM, Portkey or similar as the core.
- Never invent benchmark numbers. Results go in docs/benchmarks.md only from real runs, with run counts.
- Red-team attacks run only against our own demo-app.
- Record every design decision in docs/decisions.md (decision, reason, alternative rejected).
- Windows: always write files as UTF-8 (Python: encoding='utf-8'). Prefer the Edit/Write tools over shell
  heredocs or Python one-liners for editing files.

## Current phase
Phase 2: security. (Update this line at the start of each phase.)