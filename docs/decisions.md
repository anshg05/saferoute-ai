# Design decisions

## 2026-12-07 — Forward chat completions as a pass-through (Phase 0)
- **Decision:** `/v1/chat/completions` validates only `model`, `messages` and `stream`, lets every other OpenAI field pass through, and returns the provider's response (and provider errors) unchanged.
- **Reason:** keeps SafeRoute a drop-in replacement for the OpenAI SDK; new OpenAI parameters and provider extras (e.g. `x_groq`) work without code changes.
- **Alternative rejected:** a fully typed request/response model for every OpenAI field — more code to maintain and it would silently drop fields we didn't list.
- **Update:** fields other than `model` and `messages` are sent through the SDK's `extra_body`, because the SDK raises `TypeError` (a SafeRoute 500) on unknown keyword arguments; `extra_body` delivers them unchanged so the provider returns its own 4xx.

## 2026-12-07 — CI with GitHub Actions (Phase 0)
- **Decision:** `tests.yml` runs `uv sync --locked`, ruff check, ruff format check and pytest on every pull request and on pushes to `main`; it uses a read-only token, no secrets, and pins `setup-uv` and uv to exact versions.
- **Reason:** every change is checked on a clean machine with the locked dependencies; tests mock Groq, so CI needs no API key and cannot leak one.
- **Alternative rejected:** running checks only locally (pre-commit) — easy to skip, and the Phase 3 eval gate needs CI anyway.

## 2026-12-07 — Docker Compose for local development (Phase 0)
- **Decision:** one `docker-compose.yml` runs api, Postgres (`pgvector/pgvector:pg17`) and Redis (`redis:7-alpine`), each with a healthcheck; the API image installs from `uv.lock` (`uv sync --locked`) and runs as a non-root user. Postgres and Redis publish no host ports yet.
- **Reason:** one command starts the same stack for everyone; the lockfile makes the image install exactly the versions we tested; exposing database ports is not needed until we inspect them.
- **Alternative rejected:** installing Postgres and Redis directly on Windows — versions drift between machines and the pgvector extension is harder to install.

## 2026-12-07 — Inject the provider client with FastAPI `Depends`
- **Decision:** the endpoint gets its `AsyncOpenAI` client from `get_groq_client()` via `Depends`; settings load lazily on first request.
- **Reason:** tests swap in a fake client with `app.dependency_overrides`, so they need no network and no API key.
- **Alternative rejected:** a module-level client created at import — tests would need a real key set before importing, and mocking means patching globals.
