from datetime import timedelta
from urllib.parse import parse_qsl, urlencode, urlparse

import pytest
from prisma import Prisma

from backend.data import db as db_module
from backend.data.db import DISCONNECT_TIMEOUT
from backend.data.db_config import build_database_url


@pytest.fixture(scope="session")
def server():
    yield None


@pytest.mark.parametrize("pool_mode", ["", "session"])
async def test_blank_url_options_do_not_break_startup(pool_mode):
    parsed = urlparse(db_module.DATABASE_URL)
    query = dict(parse_qsl(parsed.query))
    query.update(
        socket_timeout="", schema="", connect_timeout="", pgbouncer="", custom_option=""
    )
    env = {
        "DATABASE_URL": parsed._replace(query=urlencode(query)).geturl(),
        "DB_POOL_MODE": pool_mode,
    }
    if not pool_mode:
        env["DB_CONNECTION_LIMIT"] = "4"
    configured_url = build_database_url(env)
    assert not any(
        value == ""
        for _, value in parse_qsl(
            urlparse(configured_url).query, keep_blank_values=True
        )
    )
    client = Prisma(
        datasource={"url": configured_url}, connect_timeout=timedelta(seconds=5)
    )
    try:
        await client.connect()
        assert await client.query_raw("SELECT 1 AS one") == [{"one": 1}]
    finally:
        await client.disconnect(DISCONNECT_TIMEOUT)
