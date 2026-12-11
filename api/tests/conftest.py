import asyncio
import os
import uuid
from collections.abc import Iterator
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest

from saferoute.auth import ApiKey, require_api_key
from saferoute.guardrails.injection import InputGuardrail, get_input_guardrail
from saferoute.main import app

TEST_KEY = ApiKey(id=1, name="test", rate_limit_rpm=None)


@pytest.fixture(autouse=True)
def authenticated() -> Iterator[None]:
    """Every test is a request from a valid key, unless it removes this override."""
    app.dependency_overrides[require_api_key] = lambda: TEST_KEY
    yield
    app.dependency_overrides.pop(require_api_key, None)


@pytest.fixture
def database_url() -> Iterator[str]:
    """A brand-new empty Postgres database, dropped after the test.

    Needs TEST_DATABASE_URL (a user allowed to create databases); skipped without it.
    """
    admin_url = os.environ.get("TEST_DATABASE_URL")
    if not admin_url:
        pytest.skip("set TEST_DATABASE_URL to run against real Postgres")
    name = f"saferoute_test_{uuid.uuid4().hex[:8]}"

    async def admin(sql: str) -> None:
        conn = await asyncpg.connect(admin_url)
        try:
            await conn.execute(sql)
        finally:
            await conn.close()

    asyncio.run(admin(f'CREATE DATABASE "{name}"'))
    try:
        yield urlunsplit(urlsplit(admin_url)._replace(path=f"/{name}"))
    finally:
        asyncio.run(admin(f'DROP DATABASE "{name}" WITH (FORCE)'))


@pytest.fixture(autouse=True)
def guardrail_rules_only() -> Iterator[None]:
    """Tests never load the 740 MB model or call the judge, whatever .env says."""
    app.dependency_overrides[get_input_guardrail] = lambda: InputGuardrail(
        None, None, 0.5, 0.5
    )
    yield
    app.dependency_overrides.pop(get_input_guardrail, None)
