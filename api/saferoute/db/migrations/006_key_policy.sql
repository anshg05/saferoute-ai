-- What each app key's guardrails do when they find something (docs/decisions.md).
-- The defaults are what every key did before this migration. log = check and record only.
ALTER TABLE api_keys
    ADD COLUMN IF NOT EXISTS injection text NOT NULL DEFAULT 'block'
        CHECK (injection IN ('block', 'log')),
    ADD COLUMN IF NOT EXISTS pii text NOT NULL DEFAULT 'mask'
        CHECK (pii IN ('mask', 'block', 'log')),
    ADD COLUMN IF NOT EXISTS leak text NOT NULL DEFAULT 'block'
        CHECK (leak IN ('block', 'log'));

-- PII in the request: allow | mask | block | would_mask | would_block (a stream, which
-- masking can't cover) | degraded (Presidio down, let through under log). NULL: not checked.
-- Under log, guardrail_verdict and output_verdict can now be would_block / would_mask too.
ALTER TABLE request_logs
    ADD COLUMN IF NOT EXISTS pii_verdict text;
