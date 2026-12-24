import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

from backend.data.db_config import build_database_url, session_pooler_url


@pytest.fixture(scope="session")
def server():
    yield None


@pytest.mark.parametrize(
    ("pool_mode", "expected"),
    [
        (
            "session",
            "postgresql://u:p@pooler.example.com:5432/postgres?schema=platform&connection_limit=4",
        ),
        (
            "",
            "postgresql://u:p@pooler.example.com:6543/postgres?pgbouncer=true&schema=platform&connection_limit=4",
        ),
        (
            "Session",
            "postgresql://u:p@pooler.example.com:6543/postgres?pgbouncer=true&schema=platform&connection_limit=4",
        ),
    ],
    ids=["session mode", "default", "unsupported mode"],
)
def test_pool_mode_decides_the_database_url(pool_mode, expected):
    assert (
        build_database_url(
            {
                "DATABASE_URL": "postgresql://u:p@pooler.example.com:6543/postgres"
                "?pgbouncer=true&schema=platform",
                "DB_POOL_MODE": pool_mode,
                "DB_CONNECTION_LIMIT": "4",
            }
        )
        == expected
    )


def test_an_unconfigured_url_keeps_the_default():
    assert build_database_url({}) == "postgresql://localhost:5432"


@pytest.mark.parametrize("pool_mode", ["", "Session"])
def test_without_overrides_the_configured_url_is_unchanged(pool_mode):
    url = "postgresql://u:p@pooler:6543/db?pgbouncer=true&options=first&options=last&custom="
    assert (
        build_database_url(
            {"DATABASE_URL": url, "DB_POOL_MODE": pool_mode, "DB_CONNECTION_LIMIT": ""}
        )
        == url
    )


@pytest.mark.parametrize("pool_mode", ["session", ""])
def test_pool_mode_and_limits_keep_existing_query_semantics(pool_mode):
    configured = build_database_url(
        {
            "DATABASE_URL": "postgresql://u:p@pooler.example.com:6543/postgres"
            "?pgbouncer=true&options=&options=-csearch_path%3Dplatform"
            "&socket_timeout=0&max_connection_lifetime=0&max_idle_connection_lifetime=60"
            "&application_name=&sslpassword=&custom_option="
            "&connection_limit=1&connection_limit=2&connect_timeout=1"
            "&pool_timeout=1&statement_cache_size=1",
            "DB_POOL_MODE": pool_mode,
            "DB_CONNECTION_LIMIT": "4",
            "DB_CONNECT_TIMEOUT": "5",
            "DB_POOL_TIMEOUT": "6",
            "DB_STATEMENT_CACHE_SIZE": "0",
        }
    )
    port = 5432 if pool_mode == "session" else 6543
    pgbouncer = "" if pool_mode == "session" else "pgbouncer=true&"
    assert configured == (
        f"postgresql://u:p@pooler.example.com:{port}/postgres?{pgbouncer}"
        "options=-csearch_path%3Dplatform"
        "&socket_timeout=0&max_connection_lifetime=0&max_idle_connection_lifetime=60"
        "&connection_limit=4&connect_timeout=5&pool_timeout=6&statement_cache_size=0"
    )


@pytest.mark.parametrize(
    ("pool_mode", "separator"),
    [
        ("session", "/"),
        ("session", "?"),
        ("session", "#"),
        ("session", "／"),
        ("", "／"),
    ],
)
def test_malformed_urls_do_not_expose_passwords(pool_mode, separator):
    with pytest.raises(ValueError, match="percent-encode special characters") as raised:
        build_database_url(
            {
                "DATABASE_URL": f"postgresql://user:private-password{separator}suffix"
                "@pooler.example.com:6543/postgres?pgbouncer=true",
                "DB_POOL_MODE": pool_mode,
                "DB_CONNECTION_LIMIT": "4",
            }
        )
    assert "private-password" not in "".join(traceback.format_exception(raised.value))


class TestSessionPoolerURL:
    def test_the_transaction_pooler_becomes_the_session_pooler(self):
        url = (
            "postgresql://postgres.ref:p%40ss@aws-0-us-east-2.pooler.supabase.com:6543"
            "/postgres?pgbouncer=true&schema=platform&connection_limit=16"
        )
        assert session_pooler_url(url) == (
            "postgresql://postgres.ref:p%40ss@aws-0-us-east-2.pooler.supabase.com:5432"
            "/postgres?schema=platform&connection_limit=16"
        )

    @pytest.mark.parametrize("port", [":5432", ":6432", ""])
    def test_a_url_on_another_port_keeps_it(self, port):
        url = f"postgresql://postgres:postgres@localhost{port}/postgres?schema=platform"
        assert session_pooler_url(url) == url

    def test_session_mode_preserves_other_query_parameters(self):
        url = (
            "postgresql://u:p@[::1]:6543/postgres"
            "?pgbouncer=true&options=&options=-csearch_path%3Dplatform&sslmode=require"
        )
        assert session_pooler_url(url) == (
            "postgresql://u:p@[::1]:5432/postgres"
            "?options=-csearch_path%3Dplatform&sslmode=require"
        )

    def test_pgbouncer_mode_is_dropped_wherever_the_url_points(self):
        url = "postgresql://u:p@db.example.com:6432/postgres?pgbouncer=true"
        assert (
            session_pooler_url(url) == "postgresql://u:p@db.example.com:6432/postgres"
        )


def test_fresh_import_uses_the_configured_url_and_timeout():
    env = {
        **os.environ,
        "DATABASE_URL": "postgresql://u:p@pooler.example.com:6543/postgres"
        "?pgbouncer=true&schema=platform",
        "DB_POOL_MODE": "session",
        "DB_CONNECTION_LIMIT": "4",
        "DB_CONNECT_TIMEOUT": "",
        "DB_POOL_TIMEOUT": "6",
        "DB_STATEMENT_CACHE_SIZE": "",
    }
    printed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from backend.data import db; "
            "print(json.dumps([db.DATABASE_URL, db.SESSION_POOLER_PORT_REWRITTEN, "
            "db.HTTP_TIMEOUT]))",
        ],
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert json.loads(printed.stdout.strip().splitlines()[-1]) == [
        "postgresql://u:p@pooler.example.com:5432/postgres"
        "?schema=platform&connection_limit=4&pool_timeout=6",
        True,
        6,
    ]
