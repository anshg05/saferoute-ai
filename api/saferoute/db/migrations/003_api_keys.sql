-- App API keys. Only the SHA-256 hash of a key is stored; the key itself is shown
-- once, when scripts/manage_keys.py creates it.
CREATE TABLE IF NOT EXISTS api_keys (
    id bigserial PRIMARY KEY,
    name text NOT NULL,
    key_prefix text NOT NULL,             -- first characters, to tell keys apart in lists
    key_hash text NOT NULL UNIQUE,        -- hex SHA-256 of the full key
    rate_limit_rpm integer,               -- NULL: use RATE_LIMIT_RPM from config
    created_at timestamptz NOT NULL DEFAULT now(),
    revoked_at timestamptz                -- NULL: active
);

-- Which key made each request (NULL for rows from before keys existed).
ALTER TABLE request_logs
    ADD COLUMN IF NOT EXISTS api_key_id bigint REFERENCES api_keys (id);
