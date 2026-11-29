import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse

import pytest
from prisma import Prisma

from backend.data import db as db_module
from backend.data.db import DISCONNECT_TIMEOUT


@pytest.fixture(scope="session")
def server():
    yield None


@pytest.mark.parametrize("pool_mode", ["", "session"])
@pytest.mark.parametrize(
    "empty_param",
    [
        "connection_limit",
        "connect_timeout",
        "pool_timeout",
        "statement_cache_size",
        "socket_timeout",
        "max_connection_lifetime",
        "max_idle_connection_lifetime",
        "pgbouncer",
        "host",
        "schema",
        "sslcert",
        "sslidentity",
        "sslmode",
        "sslaccept",
        "channel_binding",
    ],
)
async def test_blank_url_options_do_not_break_startup(pool_mode, empty_param):
    url = urlparse(db_module.DATABASE_URL)
    query = [
        (key, value)
        for key, value in parse_qsl(url.query, keep_blank_values=True)
        if key != empty_param
    ]
    query.append((empty_param, ""))
    env = {
        **os.environ,
        "DATABASE_URL": url._replace(query=urlencode(query)).geturl(),
        "DB_POOL_MODE": pool_mode,
        "DB_CONNECTION_LIMIT": "" if empty_param == "connection_limit" else "4",
        "DB_CONNECT_TIMEOUT": "5" if empty_param == "connection_limit" else "",
        "DB_POOL_TIMEOUT": "",
        "DB_STATEMENT_CACHE_SIZE": "",
    }
    printed = subprocess.run(
        [sys.executable, "-c", "from backend.data import db; print(db.DATABASE_URL)"],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    configured_url = printed.stdout.strip().splitlines()[-1]
    client = Prisma(
        datasource={"url": configured_url},
        connect_timeout=timedelta(seconds=5),
    )
    try:
        await client.connect()
        assert await client.query_raw("SELECT 1 AS one") == [{"one": 1}]
        assert empty_param not in dict(
            parse_qsl(urlparse(configured_url).query, keep_blank_values=True)
        )
    finally:
        await client.disconnect(DISCONNECT_TIMEOUT)
