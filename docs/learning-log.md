# Learning log

## 2026-12-07 — Phase 0: scaffold
- `uv` manages the Python version (pinned to 3.12 in `.python-version`) and dependencies; `uv.lock` records exact versions so every machine installs the same thing.
- FastAPI turns a plain Python function into an HTTP endpoint with a decorator (`@app.get("/health")`); a health check lets Docker and hosting platforms ask "are you alive?".
- `TestClient` calls the app in-process, so tests check endpoints without starting a real server.

## 2026-12-07 — Phase 0: forward chat completions to Groq
- Keeping the exact OpenAI request/response format means any OpenAI-SDK app can switch to SafeRoute by changing only `base_url`.
- `pydantic-settings` reads `GROQ_API_KEY` from `.env` into a typed `Settings` object; the key never appears in code.
- Dependency injection (`Depends`) lets tests replace the real Groq client with a fake one, so tests are fast, free and offline.
