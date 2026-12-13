"""Send every route of ``backend.api.rest_api.app`` as each seeded account,
in a fixed order, and write the answers with ids and times replaced by
placeholders (see ``org_gate_answers.py`` for the whole check).

Run with ``ENABLE_PLATFORM_PAYMENT=true``, ``PYTHONHASHSEED=0`` (so sets list
in the same order in both recordings) and no ``FORCE_FLAG_*`` or
``FORCE_ALL_FLAGS``:

    python -m scripts.org_gate_answers_record seed.json answers.json

As a best effort against reaching an outside service, it refuses Python
socket connections to any host but loopback, the database and RabbitMQ hosts
in its environment, and the Redis cluster's nodes. It first
deletes the Redis keys that name a seeded account (rate-limit counts), and
signs the shared cache with a key of its own, so no cached answer is shared
with another recording.
"""

import asyncio
import hashlib
import json
import os
import re
import socket
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlparse

import httpx
from autogpt_libs.auth import get_optional_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel
from starlette.routing import BaseRoute, Mount, Route

from backend.api.rest_api import app
from backend.data import db, redis_client
from backend.data.block import initialize_blocks
from backend.util import cache as shared_cache
from backend.util import feature_flag
from backend.util.feature_flag import Flag
from scripts.org_gate_answers import Answer, Recording, Seed, SeededAccount

# Fills every path parameter the seed has no value for.
PLACEHOLDER_ID = "00000000-0000-4000-8000-000000000000"
REQUEST_TIMEOUT_SECONDS = 20
# Sent last for an account: it closes the account for every request after it.
ACCOUNT_ENDING = {"POST /api/internal/account/deletion"}
# Bodies the organization routes accept, so their handlers run; every other
# route gets an empty object.
BODIES: dict[str, dict[str, Any]] = {
    "POST /api/internal/orgs": {
        "name": "Route answers",
        "slug": "route-answers-{variant}",
    },
    "PATCH /api/internal/orgs/{org_id}": {"name": "Route answers"},
    "POST /api/internal/orgs/{org_id}/aliases": {"alias_slug": "route-alias-{variant}"},
    "POST /api/internal/orgs/{org_id}/transfer-ownership": {
        "new_owner_id": PLACEHOLDER_ID
    },
    "POST /api/internal/orgs/{org_id}/invitations": {
        "email": "invitee-{variant}@example.com"
    },
    "POST /api/internal/orgs/{org_id}/workspaces": {"name": "Route answers {variant}"},
    "PATCH /api/internal/orgs/{org_id}/workspaces/{ws_id}": {"name": "Route answers"},
    "POST /api/internal/orgs/{org_id}/workspaces/{ws_id}/members": {
        "user_id": PLACEHOLDER_ID
    },
}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)
# A page's CSP nonce, and how long something took, differ on every request.
_NONCE = re.compile(r'nonce="[^"]*"')
_TIMING = re.compile(r'"(\w*(?:elapsed|duration|latency)\w*)":\s*-?[\d.]+(e-?\d+)?')
_PATH_PARAM = re.compile(r"\{(\w+)(:[^}]*)?\}")


class Variant(BaseModel):
    """An account acting in its personal organization, or in its team one."""

    name: str
    account: SeededAccount | None = None
    in_team_org: bool = False


def main() -> None:
    seed = Seed.model_validate_json(Path(sys.argv[1]).read_text())
    recording = asyncio.run(record(seed))
    Path(sys.argv[2]).write_text(recording.model_dump_json(indent=1))


async def record(seed: Seed) -> Recording:
    if os.environ.get("ENABLE_PLATFORM_PAYMENT", "").lower() != "true":
        raise SystemExit("set ENABLE_PLATFORM_PAYMENT=true so the paywall answers")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("set PYTHONHASHSEED=0 so both recordings order sets alike")
    # Read before the guard: the cache clean-up's SCAN goes to every primary
    # of the Redis cluster, at the address each node announces.
    redis_hosts = await _redis_hosts()
    with (
        _egress_to_services_only(redis_hosts),
        _flag_on_for(seed),
        _own_shared_cache(),
    ):
        await db.connect()
        try:
            await initialize_blocks()
            await _forget_cached_answers(seed)
            return Recording(answers=await _send_all(seed))
        finally:
            await redis_client.disconnect_async()
            await db.disconnect()


async def _send_all(seed: Seed) -> list[Answer]:
    calls = sorted(_route_calls(app.routes, ""), key=_order)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    answers: list[Answer] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://answers") as c:
        for variant in _variants(seed):
            _sign_in(variant.account)
            for method, path in calls:
                # A client address of its own, the same in every recording:
                # limits counted per address then never depend on timing.
                n = len(answers)
                transport.client = (f"10.{n >> 16 & 255}.{n >> 8 & 255}.{n & 255}", 1)
                answers.append(await _send(c, variant, seed, method, path))
    _sign_in(None)
    return answers


async def _send(
    client: httpx.AsyncClient, variant: Variant, seed: Seed, method: str, path: str
) -> Answer:
    route = f"{method} {path}"
    body = json.loads(
        json.dumps(BODIES.get(route, {})).replace("{variant}", _slug(variant))
    )
    try:
        response = await asyncio.wait_for(
            client.request(
                method, _fill(path, variant), json=body, headers=_headers(variant)
            ),
            REQUEST_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        return Answer(
            variant=variant.name, route=route, status=None, digest="", body="timeout"
        )
    text = _normalise(response.text, seed)
    return Answer(
        variant=variant.name,
        route=route,
        status=response.status_code,
        digest=hashlib.sha256(text.encode()).hexdigest(),
        body=text[:2000],
    )


def _variants(seed: Seed) -> list[Variant]:
    variants = [Variant(name="signed_out")]
    for account in seed.accounts:
        variants.append(Variant(name=account.label, account=account))
        if account.team_org_id:
            variants.append(
                Variant(name=f"{account.label}@team", account=account, in_team_org=True)
            )
    return variants


def _route_calls(routes: list[BaseRoute], prefix: str) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    for route in routes:
        if isinstance(route, Route):
            methods = sorted((route.methods or set()) - {"HEAD", "OPTIONS"})
            calls.extend((method, prefix + route.path) for method in methods)
        elif isinstance(route, Mount):
            calls.extend(_route_calls(route.routes, prefix + route.path))
    return calls


def _order(call: tuple[str, str]) -> tuple[bool, int, str, str]:
    """Reads first, then writes, then deletes; whatever closes the account last."""
    method, path = call
    rank = {"GET": 0, "DELETE": 2}.get(method, 1)
    return f"{method} {path}" in ACCOUNT_ENDING, rank, path, method


def _fill(path: str, variant: Variant) -> str:
    account = variant.account
    if account is None:
        return _PATH_PARAM.sub(PLACEHOLDER_ID, path)
    org_id = account.team_org_id if variant.in_team_org else account.personal_org_id
    team = account.team_org_team_id if variant.in_team_org else account.personal_team_id
    values = {
        "org_id": org_id,
        "ws_id": team,
        "team_id": team,
        "uid": account.user_id,
        "user_id": account.user_id,
        "token": account.invitation_token,
        "invitation_id": account.invitation_id,
    }
    return _PATH_PARAM.sub(lambda m: values.get(m.group(1)) or PLACEHOLDER_ID, path)


def _headers(variant: Variant) -> dict[str, str]:
    account = variant.account
    if account is None or not variant.in_team_org or account.team_org_id is None:
        return {}
    return {
        "X-Org-Id": account.team_org_id,
        "X-Team-Id": account.team_org_team_id or "",
    }


def _slug(variant: Variant) -> str:
    return variant.name.replace("@", "-at-").replace("_", "-")


def _sign_in(account: SeededAccount | None) -> None:
    if account is None:
        app.dependency_overrides.pop(get_jwt_payload, None)
        app.dependency_overrides.pop(get_optional_user_id, None)
        return
    payload = {"sub": account.user_id, "email": account.email, "role": "user"}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_optional_user_id] = lambda: account.user_id


def _normalise(text: str, seed: Seed) -> str:
    """The answer with each seeded id named, and with generated ids, times, CSP
    nonces and durations replaced, so two recordings compare by meaning."""
    for account in seed.accounts:
        for field, value in account.model_dump(exclude={"label", "flag_on"}).items():
            if value:
                text = text.replace(value, f"<{account.label}.{field}>")
    text = _TIME.sub("<time>", _UUID.sub("<uuid>", text))
    return _TIMING.sub(r'"\1":"<n>"', _NONCE.sub('nonce="<nonce>"', text))


async def _forget_cached_answers(seed: Seed) -> None:
    """Delete the Redis keys naming a seeded id, so no rate-limit count or
    cached answer from an earlier recording is still there."""
    redis = await redis_client.get_redis_async()
    ids = {
        value
        for account in seed.accounts
        for value in (account.user_id, account.personal_org_id, account.team_org_id)
        if value
    }
    for value in ids:
        async for key in redis.scan_iter(match=f"*{value}*", count=1000):
            await redis.delete(key)


def _flag_on_for(seed: Seed) -> Any:
    """``SHOW_ORG_SETTINGS`` answered on, as PostHog would, for the seeded
    accounts marked ``flag_on``; every other flag read is left as it is."""
    users = {account.user_id for account in seed.accounts if account.flag_on}
    read = feature_flag._evaluate_flag_value

    async def answer(
        flag_key: str, user_id: str, *args: Any, **kwargs: Any
    ) -> tuple[Any, bool]:
        if flag_key == Flag.SHOW_ORG_SETTINGS.value and user_id in users:
            return True, True
        return await read(flag_key, user_id, *args, **kwargs)

    return patch.object(feature_flag, "_evaluate_flag_value", answer)


def _own_shared_cache() -> Any:
    """Sign the shared cache with a key of this recording's own. An entry
    another recording or process wrote then fails its check and reads as a
    miss, so no answer comes from a cache filled on another database copy.
    The keys hash their arguments, so they can't be found and deleted by id."""
    key = os.urandom(32)
    return patch.object(shared_cache, "_get_hmac_key", lambda: key)


async def _redis_hosts() -> set[str]:
    """The hosts the Redis cluster client connects to: the one it starts from
    (``REDIS_CLUSTER_HOST`` or ``REDIS_HOST``) and every node the cluster
    announces."""
    redis = await redis_client.get_redis_async()
    return {redis_client.HOST} | {node.host for node in redis.get_nodes()}


def _egress_to_services_only(redis_hosts: set[str]) -> Any:
    """Refuse, as a best effort, a Python socket connection to any host but
    loopback, the database, RabbitMQ and the Redis cluster's nodes."""
    hosts = {
        urlparse(os.environ["DATABASE_URL"]).hostname or "localhost",
        os.environ.get("RABBITMQ_HOST", "localhost"),
        *redis_hosts,
    }
    allowed = {"127.0.0.1", "::1"} | {
        str(info[4][0]) for host in hosts for info in socket.getaddrinfo(host, None)
    }
    connect = socket.socket.connect

    def guarded(sock: socket.socket, address: Any) -> None:
        family = sock.family in (socket.AF_INET, socket.AF_INET6)
        if family and address[0] not in allowed:
            raise ConnectionRefusedError(f"route answers: no egress to {address[0]}")
        connect(sock, address)

    return patch.object(socket.socket, "connect", guarded)


if __name__ == "__main__":
    main()
