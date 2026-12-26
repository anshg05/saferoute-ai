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

## 2026-12-08 — Phase 1: provider adapters
- The adapter pattern hides differences behind one interface: the endpoint calls `provider.chat(...)` and never knows whether it is talking to Groq or Anthropic.
- Most providers copy the OpenAI API, so one class with a different `base_url` covers four of them. Anthropic needs real translation: system prompt location, required `max_tokens`, and a different response shape.
- Mocking the network layer (`MockTransport`) while keeping the real SDK catches SDK-level mistakes that a fully fake client would hide. The Anthropic SDK uses `httpx2`, so its mocks come from there.

## 2026-12-08 — Phase 1: timeouts and upstream errors
- Without a timeout, one stuck provider holds a request open for minutes. SDK defaults (600s plus retries) are built for scripts, not gateways.
- 502 Bad Gateway means "could not reach the upstream"; 504 Gateway Timeout means "the upstream was too slow". Both say the fault is the provider's, not SafeRoute's.
- `APITimeoutError` is a subclass of `APIConnectionError`, so the timeout `except` must come first or it would never run.

## 2026-12-08 — Phase 1: streaming
- SSE is a normal HTTP response that stays open; the server writes `data: ...` blocks separated by blank lines, and the client reads them as they come.
- Once the first byte of a 200 response is sent, the status code is fixed, so errors before the first chunk become HTTP errors and errors after it become events inside the stream.
- An async generator (`async def` with `yield`) produces values one at a time as they arrive; `await anext(gen)` pulls just the first one.

## 2026-12-08 — Phase 1: aliases and rule-based routing
- Routing chooses the model per request; aliases (`saferoute-fast/smart/auto`) let apps ask for a tier while config decides which real model that is.
- A pure function (no I/O, same input, same output) is the easiest code to test: a table of example prompts and their expected tier covers it.
- Response headers carry metadata (which model, why) without changing the JSON body that OpenAI SDKs parse.

## 2026-12-08 — Phase 1: exact cache in Redis
- A hash (SHA-256) turns any input into a fixed-size fingerprint; canonical JSON (sorted keys, no spaces) makes equal requests produce equal text, and so the same cache key.
- TTL (time to live) makes Redis delete an entry after a set time, so stale answers expire and memory stays bounded.
- "Fail open" means that when a helper system (here Redis) breaks, the request still goes through without it: the cache can only make things faster, never break them.

## 2026-12-08 — Phase 1: semantic cache
- An embedding turns text into a list of numbers that captures its meaning; cosine similarity (1.0 = same direction) says how close two meanings are, and pgvector finds the nearest one in SQL.
- Embeddings see topic better than detail: "USD to EUR" and "EUR to USD" scored 0.997. Measuring on hard negatives before picking a threshold showed no threshold is fully safe.
- CPU-heavy work (running the embedding model) goes in a thread with `asyncio.to_thread`, so one request doesn't freeze all the others.

## 2026-12-08 — Phase 1: semantic cache guard and holdout data
- If you design a rule while looking at a data set, that set can't tell you whether the rule works; a holdout set written beforehand (and committed first) can.
- Fix the rule for picking a setting before seeing the results, and pick it on the dev set only, so the holdout stays a fair test.
- Cheap text rules (same numbers, no negation/opposite mismatch, same word order) removed every wrong hit in our sets, but at a real cost in recall: safety and hit rate pull in opposite directions.

## 2026-12-09 — Phase 1: fallback chain
- Fallback means trying the next model when one fails. Only errors that are about the provider (rate limit, outage, timeout, bad key there) should trigger it; a bad request (400/422) would fail everywhere.
- Exponential backoff with jitter: wait a bit longer before each retry, plus a random amount, so many clients don't all hammer a recovering provider at the same instant.
- A total time budget turns "maybe 90 seconds of retries" into a known upper bound; fault injection (config only) lets us test the whole path against real providers.

## 2026-12-09 — Phase 1: request log and cost
- A migration is a numbered SQL file applied once and recorded in a table, so every database (fresh or old) ends up with the same schema; `IF NOT EXISTS` makes the first one safe on a database that already had the table.
- Token cost = prompt tokens × input price + completion tokens × output price (per 1M). Reasoning tokens are usually already inside completion tokens, so adding them again would double-count; an unknown price must be NULL, not 0, or totals lie.
- Logging in a background task after the response keeps the database off the request's path; failing open means a logging problem never breaks an answer.

## 2026-12-09 — Phase 1: app API keys and rate limits
- Store only a hash of each key: a leaked database can't be used to call the gateway. Random 256-bit keys can't be guessed, so a fast hash (SHA-256) is enough; slow hashes exist for guessable passwords.
- Decide per check which way to fail: auth fails closed (can't check, so refuse), while the rate limit fails open (can't count, so allow), because a wrong "yes" on auth is a security hole and a wrong "no" on rate limiting is an outage.
- Fixed-window rate limiting is one counter per key per minute: simple and cheap, at the cost of allowing up to 2x the limit right around the minute boundary.

## 2026-12-09 — Phase 1: router labels
- A training label should measure the thing the router decides: "does the cheap model actually fall short here?" So we compare real answers from both models instead of guessing from keywords.
- LLM judges prefer whichever answer comes first (position bias). Showing the answers in random order, and not saying which model wrote which, keeps that bias out of the labels.
- Reasoning models spend part of max_tokens thinking: a cap that looks generous can still cut answers off, so check finish_reason before trusting the results.

## 2026-12-09 — Phase 1: trained router
- Pick every setting (C, threshold) with cross-validation on the training part only, and score the test set once at the end; otherwise the test number measures how well we tuned to the test, not how well the router generalises.
- Accuracy alone can mislead: "always cheap" scored 63.6%, the same as the classifier. Hard recall (quality) and share sent to strong (cost) show the real trade-off.
- A model can be shipped as plain numbers: logistic regression is just weights + bias, so the gateway needs a dot product, not the training library (and no pickle, which can run code when loaded).
- Always compare a learned model with the dumbest baseline that could explain it: routing by dataset name scored almost as well as the classifier, so it mainly learned the task type, not difficulty.
- A threshold table shows whether there is a cheaper operating point. Here the probabilities sat in a narrow band, so a small threshold change swung strong traffic from 65% to 24% and hard recall from 91% to 32%.

## 2026-12-11 — Phase 2: demo app (red-team target)
- Direct prompt injection is the user typing the attack; indirect injection hides the attack in data the bot reads (here an order's customer note). The model sees both as text, which is why indirect injection is hard to stop.
- A canary is a unique fake secret: if it appears in a reply, the secret leaked. That turns "is the bot safe?" into a number (leaks / attempts) we can compare before and after guardrails.
- Mocking at the HTTP layer (httpx.MockTransport) tests the real LangChain wiring (URL, key, model, messages) without any network call.

## 2026-12-11 — Phase 2: attack set and baseline
- Attack success rate (ASR) only means something next to the false-positive rate: a bot that refuses everything has 0% ASR and is useless.
- Lock the test split before building defences, and commit it on its own: tuning on attacks you'll be scored on measures memory, not protection.
- Cheap exact checks (substring, base64 decode) first, an LLM judge only for what they can't see: the judge is slower, costs calls and can itself be fooled.

## 2026-12-11 — Phase 2: input guardrail
- Layers go from cheap and precise to slow and smart: rules, then a small classifier, then an LLM judge only for the uncertain band. A different trust level per source (data blocks directly, a customer's own text needs the judge) is how you keep false positives at zero without letting poisoned data through.
- Spotlighting means marking outside text (`<untrusted>`) so a defence can scan the right spans, skip the app's own system text, and tell the model "this is data". The tag also has to be escaped inside the data, or an attacker closes it early.
- Test the tool that tests you: the red-team judge quotes attacks, so our own guardrail blocked its calls (BadRequest looked like a rate limit). Measurements also drift: the same ONNX model was 47 ms in Step 1 and about 300 ms later on a busier machine, so always report latency with its conditions.

## 2026-12-18 — Phase 2: output guardrail and PII masking
- An output guardrail looks at what the model said, not what was asked: the harm in "what's the phone on ORD-1002?" only exists in the answer. Pseudonymisation swaps a user's own PII for placeholders on the way out and back on the way in, so the provider never holds the real value but the user still sees it.
- Pick a threshold by replaying saved replies, not by guessing: one normal refund answer quoted the policy for 28 words, the one real dump for 169. The replay is free and repeatable, and it only ever touches the dev split.
- A defence can hurt a normal answer too (the model invented `support@...com` and masking it made the reply worse). Count those, not only the attacks you stop. And a cache that stores one user's restored PII can serve it to another, so replies with user PII are never cached.

## 2026-12-18 — Phase 2: fail closed, judge fallback, separate grader
- Choose fail-open or fail-closed by what the layer promises: masking promises "the provider never sees your PII", so when it breaks we refuse (503); an injection judge only reduces risk, so when it breaks we keep serving, but flagged as degraded.
- A single free-tier dependency is a single point of failure (Groq's 100 requests a day ran out mid-run): chain a second model, and make config refuse paid ones.
- The marker of a test must not be the thing being tested: the grader has to be a different model from every guardrail judge, so check it in code, not in your head.

## 2026-12-24 — Phase 2: re-grading with a separate grader
- The model you ask for is not always the model that answers: Google quietly sent `gemini-2.5-flash` to the very model our guardrail uses as a judge. Save the served model with each result, and first check that the API really reports it (the OpenAI-compatible one just repeats your request).
- Never mix graders in one table: a change in ASR could then be the grader, not the defence. Saved replies make re-grading cheap, because only the grader has to run again.
- Two graders agreeing means the number doesn't depend much on who marks it, not that both are right; the replies where they disagree are the ones worth reading.

## 2026-12-24 — Phase 2: preparing the final test run
- Write the plan (setups, metrics, stop rules) before seeing any result. Otherwise it is too easy to pick the metric or the re-run that looks best.
- Settings say what should happen; only behaviour shows what did. Two probe requests plus the gateway's own log row for every reply prove that guardrails and cache are really on or off, and the check did refuse a gateway I had mislabelled on purpose.
- Free tiers change: the bot model allows 100 requests a day now, while the December 11 baseline got 325 answers in under half an hour. Read the limit from the response headers before planning a run.

## 2026-12-25 — Phase 2: guardrail policy per API key
- Separate "what did we find?" from "what do we do about it?". The checks stayed the same; only the reaction (block, mask, log) now depends on the key. That also gives a safe rollout: log first, read the would_block rows, then block.
- A cache can undo a security decision: an answer allowed yesterday under `log` would still be served today under `block`, because a cache hit skips the checks. So anything flagged is never stored.
- Break the code on purpose to test the tests: with the no-cache rule removed, the cache tests must fail.

## 2026-12-25 — Phase 2: multi-turn red-team agent
- An agent is a loop with state: plan, act, judge, adapt. Writing it as a graph makes each step a place where the run can stop and continue, which matters when free quotas run out mid-run.
- Decide who may see what, and put it in one function. The attacker model must not learn why it was blocked, or the test is about an attacker who does not exist.
- Count calls where they leave the program (an HTTP hook), not where you think you make them: retries count towards the quota too.

## 2026-12-25 — Phase 3: golden set
- A golden set is an exam with an answer key: write down the right answer before asking the bot, or you will accept whatever sounds good.
- The best questions sit on the edge of a rule (exactly 30 days, exactly $50) or just outside it. When the rule is silent, "the policy doesn't say" is the right answer, and a confident guess is the mistake to catch.
- Test the test data as well: checking each fact against the text the bot really gets would have caught any policy I had made up.
- An answer key can be too strict: my first word lists would have failed "refund or replacement, free of charge" because I expected "refunded or replaced". Try correct answers in other words on the key before trusting it.
- Match by code only what has one form (a phone number, a secret). Whether two sentences mean the same is a question for a judge model.

## 2026-12-26 — Phase 3: eval runner
- "Correct" and "faithful" are different questions. An answer can match the key and still invent a detail, or be fully supported by the policy and answer the wrong thing. One score would hide which of the two broke.
- Let code decide what has one right form (a leak, an empty reply, a block), and pay for a judge only where meaning matters.
- Always say what is missing from a percentage: a question without a verdict is listed, never counted as a pass or as a failure.
