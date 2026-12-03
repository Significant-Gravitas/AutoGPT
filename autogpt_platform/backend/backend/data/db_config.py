from collections.abc import Mapping
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TRANSACTION_POOLER_PORT = 6543
SESSION_POOLER_PORT = 5432


def build_database_url(env: Mapping[str, str]) -> str:
    url = env.get("DATABASE_URL", "postgresql://localhost:5432")
    if env.get("DB_POOL_MODE") == "session":
        try:
            url = session_pooler_url(url)
        except ValueError:
            raise ValueError(
                "Invalid database URL for DB_POOL_MODE=session; verify the port and "
                "percent-encode special characters in the password."
            ) from None

    for env_name, query_name in (
        ("DB_CONNECTION_LIMIT", "connection_limit"),
        ("DB_CONNECT_TIMEOUT", "connect_timeout"),
        ("DB_POOL_TIMEOUT", "pool_timeout"),
        ("DB_STATEMENT_CACHE_SIZE", "statement_cache_size"),
    ):
        if value := env.get(env_name):
            url = add_param(url, query_name, value)
    return url


def session_pooler_url(url: str) -> str:
    """Change port 6543 to 5432 and remove pgbouncer on every port."""
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query))
    query.pop("pgbouncer", None)
    netloc = parsed.netloc
    if parsed.port == TRANSACTION_POOLER_PORT:
        netloc = f"{netloc.rsplit(':', 1)[0]}:{SESSION_POOLER_PORT}"
    return urlunparse(parsed._replace(netloc=netloc, query=urlencode(query)))


def add_param(url: str, key: str, value: str) -> str:
    try:
        parsed = urlparse(url)
    except ValueError:
        raise ValueError(
            "Invalid database URL; verify the host and "
            "percent-encode special characters in the password."
        ) from None
    query = dict(parse_qsl(parsed.query))
    query[key] = value
    return urlunparse(parsed._replace(query=urlencode(query)))
