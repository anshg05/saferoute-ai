# Learning log

## 2026-12-07 — Phase 0: scaffold
- `uv` manages the Python version (pinned to 3.12 in `.python-version`) and dependencies; `uv.lock` records exact versions so every machine installs the same thing.
- FastAPI turns a plain Python function into an HTTP endpoint with a decorator (`@app.get("/health")`); a health check lets Docker and hosting platforms ask "are you alive?".
- `TestClient` calls the app in-process, so tests check endpoints without starting a real server.

## 2026-12-07 — Phase 0: forward chat completions to Groq
- Keeping the exact OpenAI request/response format means any OpenAI-SDK app can switch to SafeRoute by changing only `base_url`.
- `pydantic-settings` reads `GROQ_API_KEY` from `.env` into a typed `Settings` object; the key never appears in code.
- Dependency injection (`Depends`) lets tests replace the real Groq client with a fake one, so tests are fast, free and offline.

## 2026-12-07 — Phase 0: Docker Compose
- A Dockerfile is the recipe, an image is the built package, a container is a running copy; Compose starts several containers together on one private network.
- Healthchecks let Docker report each service as "healthy" only when it really answers (`/health`, `pg_isready`, `redis-cli ping`), not just when the process started.
- A named volume (`pgdata`) keeps Postgres data when containers are recreated; `.dockerignore` keeps `.env` and `.venv` out of the image.

## 2026-12-07 — Phase 0: CI with GitHub Actions
- A workflow (YAML in `.github/workflows/`) runs on events like a push or pull request; it has jobs (each on a fresh VM) made of steps (commands or ready-made actions).
- `uv sync --locked` fails if `uv.lock` is out of date with `pyproject.toml`, so CI catches dependency changes that were not locked.
- Because tests mock Groq, CI needs no secrets; `permissions: contents: read` gives the workflow the least access it needs.
