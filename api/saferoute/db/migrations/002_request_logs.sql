-- One row per /v1/chat/completions request. Never stores prompt or response text.
CREATE TABLE IF NOT EXISTS request_logs (
    id bigserial PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    request_id uuid NOT NULL UNIQUE,     -- also sent as the x-saferoute-request-id header
    requested_model text NOT NULL,       -- what the client asked for, e.g. saferoute-auto
    route text,                          -- route label, e.g. cheap:simple, direct
    final_model text,                    -- answered (or, on error, last tried)
    provider text,
    fallback_path text,                  -- x-saferoute-fallback, when there was one
    cache_status text,                   -- hit, semantic_hit, miss, bypass
    streamed boolean NOT NULL,
    status_code integer NOT NULL,
    error_type text,
    prompt_tokens integer,
    completion_tokens integer,           -- includes reasoning tokens
    reasoning_tokens integer,
    cost_usd double precision,           -- NULL when the price or usage is unknown
    cost_inr double precision,
    usd_inr_rate double precision,       -- the rate used for this row
    cost_saved_usd double precision,     -- cache hits: what the call would have cost
    latency_ms integer NOT NULL,
    ttft_ms integer                      -- streaming: time to the first chunk
);

CREATE INDEX IF NOT EXISTS request_logs_created_at ON request_logs (created_at);
