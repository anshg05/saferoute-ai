-- Semantic cache (moved here from cache/semantic.py). Written with IF NOT EXISTS so it
-- also runs cleanly on databases that already have the table from before migrations.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS semantic_cache (
    id bigserial PRIMARY KEY,
    model text NOT NULL,
    context_hash text NOT NULL,
    embedding vector(384) NOT NULL,  -- output size of BAAI/bge-small-en-v1.5
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS semantic_cache_lookup
    ON semantic_cache (model, context_hash, created_at);

-- The guard compares questions. Rows from before this column have '' and never match.
ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS question text NOT NULL DEFAULT '';
