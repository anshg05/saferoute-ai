"""Print the last 20 request-log rows and totals. Reads DATABASE_URL like the server.

Run from the repo root (Postgres must be up: docker compose up -d postgres):
    uv run --project api python scripts/show_logs.py
"""

import asyncio
import sys
from pathlib import Path

import asyncpg

# The api/ package is not installed, so put it on the import path to reuse its config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from saferoute.config import get_settings

LAST_ROWS = """
SELECT created_at, requested_model, route, final_model, fallback_path, cache_status,
       streamed, status_code, error_type, prompt_tokens, completion_tokens,
       reasoning_tokens, cost_usd, cost_inr, cost_saved_usd, latency_ms, ttft_ms
FROM request_logs ORDER BY id DESC LIMIT 20
"""

TOTALS = """
SELECT count(*) AS requests,
       sum(cost_usd) AS cost_usd,
       sum(cost_inr) AS cost_inr,
       count(*) FILTER (WHERE cost_usd IS NULL AND status_code < 400) AS unpriced,
       sum(cost_saved_usd) AS saved_usd,
       sum(cost_saved_usd * usd_inr_rate) AS saved_inr,
       count(*) FILTER (WHERE cache_status IN ('hit', 'semantic_hit')) AS hits,
       count(*) FILTER (WHERE cache_status IN ('hit', 'semantic_hit', 'miss'))
           AS lookups,
       count(*) FILTER (WHERE status_code >= 400 OR error_type IS NOT NULL) AS errors
FROM request_logs
"""


def money(value: float | None, symbol: str, digits: int = 6) -> str:
    return "unknown" if value is None else f"{symbol}{value:.{digits}f}"


async def main() -> None:
    url = get_settings().database_url
    if not url:
        sys.exit("DATABASE_URL is not set")
    conn = await asyncpg.connect(url, timeout=5)
    try:
        rows = await conn.fetch(LAST_ROWS)
        totals = await conn.fetchrow(TOTALS)
    finally:
        await conn.close()

    print(f"Last {len(rows)} requests (newest first):\n")
    header = (
        f"{'time':8}  {'asked':24} {'route':18} {'answered by':30} {'cache':12} "
        f"{'st':>3} {'tok in/out':>11} {'cost $':>10} {'saved $':>10} {'ms':>6} {'ttft':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        tokens = (
            f"{r['prompt_tokens']}/{r['completion_tokens']}"
            if r["prompt_tokens"] is not None
            else "-"
        )
        cost = "NULL" if r["cost_usd"] is None else f"{r['cost_usd']:.6f}"
        saved = "" if r["cost_saved_usd"] is None else f"{r['cost_saved_usd']:.6f}"
        status = str(r["status_code"]) + ("!" if r["error_type"] else "")
        print(
            # Stored in UTC; shown in this computer's local time.
            f"{r['created_at'].astimezone():%H:%M:%S}  {r['requested_model'][:24]:24} "
            f"{(r['route'] or '-')[:18]:18} {(r['final_model'] or '-')[:30]:30} "
            f"{(r['cache_status'] or '-') + (' S' if r['streamed'] else ''):12} "
            f"{status:>3} {tokens:>11} {cost:>10} {saved:>10} {r['latency_ms']:>6} "
            f"{r['ttft_ms'] if r['ttft_ms'] is not None else '':>5}"
        )
        if r["fallback_path"]:
            print(f"{'':10}fallback: {r['fallback_path']}")
        if r["error_type"]:
            print(f"{'':10}error: {r['error_type']}")

    t = totals
    hit_rate = f"{t['hits'] / t['lookups']:.0%}" if t["lookups"] else "n/a"
    print("\nTotals (all rows):")
    print(f"  requests:       {t['requests']}")
    print(
        f"  cost:           {money(t['cost_usd'], '$')}  /  {money(t['cost_inr'], '₹', 4)}"
        f"   ({t['unpriced']} successful rows with unknown price, not counted)"
    )
    print(
        f"  saved by cache: {money(t['saved_usd'], '$')}  /  "
        f"{money(t['saved_inr'], '₹', 4)}"
    )
    print(f"  cache hit rate: {hit_rate}  ({t['hits']} hits of {t['lookups']} lookups)")
    print(f"  errors:         {t['errors']}")
    print(
        "\nCost is at paid list prices (telemetry/prices.py), not what a free tier billed."
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    asyncio.run(main())
