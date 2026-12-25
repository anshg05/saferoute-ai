"""Create, list and revoke app API keys, and set their guardrail policy. Talks to Postgres directly (DATABASE_URL).

Run from the repo root:
    uv run --project api python scripts/manage_keys.py create --name my-app [--rpm 30]
    uv run --project api python scripts/manage_keys.py list
    uv run --project api python scripts/manage_keys.py set-policy 3 --pii block
    uv run --project api python scripts/manage_keys.py revoke 3

Policy options (create and set-policy): --injection block|log, --pii mask|block|log,
--leak block|log. log = record what would have happened, change nothing: with --pii log,
personal data reaches the provider unmasked. GUARDRAIL_ENABLED=false etc. still win.

`create` prints the full key ONCE. Only its SHA-256 hash is stored, so it can't be
shown again: if it's lost, revoke it and create a new one.
"""

import argparse
import asyncio
import sys
from collections.abc import Mapping
from pathlib import Path

import asyncpg

# The api/ package is not installed, so put it on the import path to reuse its code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from saferoute.auth import (
    CACHE_TTL_SECONDS,
    POLICY_CHOICES,
    PREFIX_LENGTH,
    hash_key,
    new_key,
)
from saferoute.config import get_settings
from saferoute.db.migrate import migrate


def policy_text(policy: Mapping[str, str]) -> str:
    return " ".join(f"{check}={policy[check]}" for check in POLICY_CHOICES)


async def create(
    conn: asyncpg.Connection, name: str, rpm: int | None, policy: dict[str, str]
) -> None:
    key = new_key()
    row = await conn.fetchrow(
        "INSERT INTO api_keys "
        "(name, key_prefix, key_hash, rate_limit_rpm, injection, pii, leak) "
        "VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id",
        name,
        key[:PREFIX_LENGTH],
        hash_key(key),
        rpm,
        *(policy[check] for check in POLICY_CHOICES),
    )
    print(
        f"Created key {row['id']} ({name}). Copy it now; it will not be shown again:\n"
    )
    print(f"    {key}\n")
    print(f"Guardrail policy: {policy_text(policy)}")
    print(
        "Put it in .env as SAFEROUTE_API_KEY=... for the scripts, or give it to the app."
    )


async def set_policy(
    conn: asyncpg.Connection, key_id: int, policy: dict[str, str | None]
) -> None:
    """Change the given parts of an active key's policy; None leaves one as it is."""
    row = await conn.fetchrow(
        "UPDATE api_keys SET injection = COALESCE($2, injection), "
        "pii = COALESCE($3, pii), leak = COALESCE($4, leak) "
        "WHERE id = $1 AND revoked_at IS NULL RETURNING injection, pii, leak",
        key_id,
        *(policy[check] for check in POLICY_CHOICES),
    )
    if row is None:
        sys.exit(f"No active key with id {key_id} (see: manage_keys.py list).")
    print(f"Key {key_id} policy: {policy_text(row)}")
    print(
        "Running servers remember keys: the old policy can apply for up to "
        f"{CACHE_TTL_SECONDS:.0f} more seconds."
    )


async def list_keys(conn: asyncpg.Connection, default_rpm: int) -> None:
    rows = await conn.fetch(
        "SELECT id, name, key_prefix, rate_limit_rpm, created_at, revoked_at, "
        "injection, pii, leak FROM api_keys ORDER BY id"
    )
    if not rows:
        print("No keys yet. Create one with: manage_keys.py create --name <app>")
        return
    print(
        f"{'id':>4}  {'prefix':13} {'name':20} {'limit/min':>13}  {'created':10}  "
        f"{'status':18}  policy"
    )
    for r in rows:
        limit = r["rate_limit_rpm"] or f"{default_rpm} (default)"
        status = f"revoked {r['revoked_at']:%Y-%m-%d}" if r["revoked_at"] else "active"
        print(
            f"{r['id']:>4}  {r['key_prefix'] + '...':13} {r['name'][:20]:20} "
            f"{limit!s:>13}  {r['created_at']:%Y-%m-%d}  {status:18}  "
            f"{policy_text(r)}"
        )


async def revoke(conn: asyncpg.Connection, key_id: int) -> None:
    result = await conn.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL",
        key_id,
    )
    if result.endswith(" 0"):
        sys.exit(f"No active key with id {key_id} (see: manage_keys.py list).")
    # Servers remember valid keys for up to 60s (auth.CACHE_TTL_SECONDS).
    print(f"Revoked key {key_id}. Running servers refuse it within 60 seconds.")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("create", help="create a key (printed once)")
    make.add_argument("--name", required=True, help="which app uses it")
    make.add_argument("--rpm", type=int, help="requests per minute (default: config)")
    commands.add_parser("list", help="list keys (never shows the key itself)")
    change = commands.add_parser("set-policy", help="change a key's guardrail policy")
    change.add_argument("id", type=int)
    for check, choices in POLICY_CHOICES.items():
        make.add_argument(f"--{check}", choices=choices, default=choices[0])
        change.add_argument(f"--{check}", choices=choices)
    drop = commands.add_parser("revoke", help="revoke a key by id")
    drop.add_argument("id", type=int)
    args = parser.parse_args()
    if args.command == "create" and args.rpm is not None and args.rpm <= 0:
        parser.error("--rpm must be a positive number")
    policy = {check: getattr(args, check, None) for check in POLICY_CHOICES}
    if args.command == "set-policy" and not any(policy.values()):
        parser.error("set-policy needs at least one of --injection, --pii, --leak")

    settings = get_settings()
    if not settings.database_url:
        sys.exit(
            "DATABASE_URL is not set (start Postgres: docker compose up -d postgres)"
        )
    conn = await asyncpg.connect(settings.database_url, timeout=5)
    try:
        await migrate(conn)  # the api_keys table may not exist yet
        if args.command == "create":
            await create(conn, args.name, args.rpm, policy)
        elif args.command == "set-policy":
            await set_policy(conn, args.id, policy)
        elif args.command == "list":
            await list_keys(conn, settings.rate_limit_rpm)
        else:
            await revoke(conn, args.id)
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
