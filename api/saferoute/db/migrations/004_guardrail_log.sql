-- Input guardrail result per request (no prompt text is stored).
ALTER TABLE request_logs
    ADD COLUMN IF NOT EXISTS guardrail_verdict text,   -- allow | block; NULL: guardrail off
    ADD COLUMN IF NOT EXISTS guardrail_layer text,     -- rules | classifier | judge (who blocked)
    ADD COLUMN IF NOT EXISTS guardrail_reason text,
    ADD COLUMN IF NOT EXISTS guardrail_score real,     -- highest classifier score
    ADD COLUMN IF NOT EXISTS guardrail_ms integer,     -- time the guardrail added
    ADD COLUMN IF NOT EXISTS guardrail_degraded boolean NOT NULL DEFAULT false;
