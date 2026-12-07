# Design decisions

## 2026-12-07 — Forward chat completions as a pass-through (Phase 0)
- **Decision:** `/v1/chat/completions` validates only `model`, `messages` and `stream`, lets every other OpenAI field pass through, and returns the provider's response (and provider errors) unchanged.
- **Reason:** keeps SafeRoute a drop-in replacement for the OpenAI SDK; new OpenAI parameters and provider extras (e.g. `x_groq`) work without code changes.
- **Alternative rejected:** a fully typed request/response model for every OpenAI field — more code to maintain and it would silently drop fields we didn't list.
- **Update:** fields other than `model` and `messages` are sent through the SDK's `extra_body`, because the SDK raises `TypeError` (a SafeRoute 500) on unknown keyword arguments; `extra_body` delivers them unchanged so the provider returns its own 4xx.

## 2026-12-07 — Inject the provider client with FastAPI `Depends`
- **Decision:** the endpoint gets its `AsyncOpenAI` client from `get_groq_client()` via `Depends`; settings load lazily on first request.
- **Reason:** tests swap in a fake client with `app.dependency_overrides`, so they need no network and no API key.
- **Alternative rejected:** a module-level client created at import — tests would need a real key set before importing, and mocking means patching globals.
