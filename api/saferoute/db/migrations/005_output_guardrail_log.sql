-- Output guardrail and PII masking result per request. Counts and reason codes only:
-- never the prompt, the reply or any PII value.
ALTER TABLE request_logs
    ADD COLUMN IF NOT EXISTS output_verdict text,      -- allow | mask | block; NULL: not checked
    ADD COLUMN IF NOT EXISTS output_reason text,       -- system_prompt_leak | pii | url | pii+url
    ADD COLUMN IF NOT EXISTS output_ms integer,       -- time the output check added
    ADD COLUMN IF NOT EXISTS pii_masked_in integer NOT NULL DEFAULT 0,   -- request values replaced by placeholders
    ADD COLUMN IF NOT EXISTS pii_masked_out integer NOT NULL DEFAULT 0,  -- reply PII the user never sent, masked
    ADD COLUMN IF NOT EXISTS urls_removed integer NOT NULL DEFAULT 0;
