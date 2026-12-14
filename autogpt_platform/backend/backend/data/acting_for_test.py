"""The scope a write is made for travels with each database manager call as
one header, and only there (`backend.data.acting_for`)."""

import asyncio
import itertools
import json
from contextvars import copy_context
from typing import Any, cast

import httpx
import pytest
from autogpt_libs.auth import OrgAction, TeamAction, permissions

from backend.data import acting_for as acting_for_module
from backend.data.acting_for import (
    ACCESS_STRICTNESS,
    ACTING_FOR_HEADER,
    ActingFor,
    access_to_act_for,
    acting_for,
    acting_for_headers,
    call_scope,
    set_acting_for,
)
from backend.data.credit import UsageTransactionMetadata
from backend.data.db_accessors import context_without_live_leases
from backend.data.db_manager import (
    DatabaseManager,
    DatabaseManagerAsyncClient,
    DatabaseManagerClient,
)
from backend.util import service as service_module
from backend.util.service import AppService, expose, get_service_client
from backend.util.service_auth import internal_auth_headers

SCOPE = ActingFor(
    user_id="user-1", organization_id="org-1", team_id="team-1", access="execute"
)


def _sent(headers: dict[str, str] | httpx.Headers) -> ActingFor:
    return ActingFor.model_validate_json(headers[ACTING_FOR_HEADER])


def test_calls_made_inside_acting_for_name_its_scope_and_no_others():
    assert acting_for_headers() == {}
    with acting_for("user-1", "org-1", "team-1", "execute"):
        outer = acting_for_headers()
        with acting_for("user-1", "org-1", None, "create"):
            inner = acting_for_headers()
        assert acting_for_headers() == outer
    assert acting_for_headers() == {}

    assert _sent(outer) == SCOPE
    assert _sent(inner) == ActingFor(
        user_id="user-1", organization_id="org-1", team_id=None, access="create"
    )


def test_work_that_outlives_what_started_it_names_no_scope():
    """It starts as it starts without leases: a write it makes names a scope
    of its own, or none, a close-out."""
    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert copy_context().run(acting_for_headers) != {}
        assert context_without_live_leases().run(acting_for_headers) == {}


def test_a_scope_set_for_a_stream_is_set_only_in_its_context():
    """`set_acting_for` keeps no token to undo, so it sets the scope only in the
    context it is given: the stream's calls name it, its caller's never do,
    and it can't be given the context its caller runs in."""
    stream = copy_context()
    set_acting_for(stream, "user-1", "org-1", "team-1", "execute")

    assert _sent(stream.run(acting_for_headers)) == SCOPE
    assert acting_for_headers() == {}

    caller = copy_context()
    with pytest.raises(RuntimeError, match="cannot enter context"):
        caller.run(set_acting_for, caller, "user-1", "org-1", "team-1", "execute")
    assert caller.run(acting_for_headers) == {}


@pytest.mark.parametrize("client", [DatabaseManagerClient, DatabaseManagerAsyncClient])
def test_both_database_manager_clients_send_the_scope(client):
    assert client.call_headers() == {}
    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert client.call_headers() == acting_for_headers()


def test_the_sync_client_sends_the_scope_on_the_call():
    """The sync client, which the credit charges go through, puts the scope
    on the request it sends, as the async one does."""
    sent: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=7)

    client = get_service_client(DatabaseManagerClient)
    inner = cast(Any, client)
    with httpx.Client(
        transport=httpx.MockTransport(answer),
        base_url=inner.base_url,
        headers=internal_auth_headers(),
    ) as http:
        inner._sync_clients[DatabaseManager.__name__] = http
        try:
            with acting_for("user-1", "org-1", "team-1", "execute"):
                spent = client.spend_credits(
                    user_id="user-1", cost=1, metadata=UsageTransactionMetadata()
                )
        finally:
            del inner._sync_clients[DatabaseManager.__name__]

    assert spent == 7
    [request] = sent
    assert request.url.path.endswith("/spend_credits")
    assert _sent(request.headers) == SCOPE


@pytest.mark.parametrize(
    "sent",
    [
        "not json",
        json.dumps({"user_id": "user-1"}),
        json.dumps({**SCOPE.model_dump(), "access": "own"}),
        json.dumps({**SCOPE.model_dump(), "extra": "field"}),
    ],
    ids=["not json", "missing fields", "unknown access", "unknown field"],
)
def test_a_malformed_scope_is_refused_rather_than_skipped(sent: str):
    """A caller that sends a scope wants the check; a header that doesn't
    parse fails the call loudly instead of letting the write through
    unchecked."""
    token = acting_for_module._call_scope_header.set(sent)
    try:
        with pytest.raises(ValueError, match="Malformed X-Acting-For header"):
            call_scope()
    finally:
        acting_for_module._call_scope_header.reset(token)


class _RecordingTransport(httpx.AsyncBaseTransport):
    """Answers in process from *app*, keeping each request as it was sent."""

    def __init__(self, app) -> None:
        self.inner = httpx.ASGITransport(app=app)
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return await self.inner.handle_async_request(request)


async def _credits_before_the_check(user_id: str) -> int:
    return 7


class _DatabaseManagerBeforeTheCheck(AppService):
    """A database manager from before the check: no middleware reads the
    header, and its methods run as they are."""

    @classmethod
    def get_port(cls) -> int:
        return 0

    get_credits = expose(_credits_before_the_check)


async def test_a_database_manager_from_before_the_check_answers_a_scoped_call(
    monkeypatch: pytest.MonkeyPatch,
):
    """During a rollout a new caller can reach an old database manager. The
    scope rides in a header, which that server ignores: the body is the
    call's arguments and nothing else, so it parses as it always has."""
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    transport = _RecordingTransport(
        _DatabaseManagerBeforeTheCheck().build_fastapi_app()
    )
    client = get_service_client(DatabaseManagerAsyncClient)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url, headers=internal_auth_headers()
    )
    try:
        with acting_for("user-1", "org-1", "team-1", "execute"):
            answer = await client.get_credits("user-1")
    finally:
        await inner.aclose()

    assert answer == 7
    [request] = transport.requests
    assert json.loads(request.content) == {"user_id": "user-1"}
    assert _sent(request.headers) == SCOPE


def test_each_access_asks_as_much_as_the_roles_that_have_it_say():
    """The order writes are checked in (`ACCESS_STRICTNESS`) follows
    who may use each access (`autogpt_libs.auth.permissions`): one asks more
    than another when it is had by fewer roles, and the same when by the same
    roles. A change to those roles that breaks the order fails here."""
    actions = {
        "view": (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS),
        "create": (OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS),
        "execute": (OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS),
        "delete": (OrgAction.CREATE_RESOURCES, TeamAction.DELETE_AGENTS),
    }
    roles = {
        access: (
            frozenset(permissions._ORG_PERMISSIONS[org_action]),
            frozenset(permissions._TEAM_PERMISSIONS[team_action]),
        )
        for access, (org_action, team_action) in actions.items()
    }
    disagreements = []
    for a, b in itertools.product(roles, repeat=2):
        same = roles[a] == roles[b]
        b_asks_more = (
            not same and roles[b][0] <= roles[a][0] and roles[b][1] <= roles[a][1]
        )
        ranked = ACCESS_STRICTNESS[b] - ACCESS_STRICTNESS[a]
        if (same and ranked != 0) or (b_asks_more and ranked <= 0):
            disagreements.append((a, b))

    assert disagreements == []


@pytest.mark.parametrize(
    "outer, accesses, expected",
    [
        (None, ("create", "view"), "create"),
        (None, ("create", "execute"), "create"),
        (("user-1", "org-1", "team-1", "delete"), ("create", "execute"), "delete"),
        (("user-1", "org-1", "team-1", "view"), ("create",), "create"),
        (("user-2", "org-1", "team-1", "delete"), ("create",), "create"),
        (("user-1", "org-1", "team-2", "delete"), ("create",), "create"),
        (("user-1", "org-2", "team-1", "delete"), ("create",), "create"),
    ],
    ids=[
        "the strictest",
        "of two that ask the same, the first",
        "never looser than the caller's for the same scope",
        "stricter than the caller's",
        "another user's replaced",
        "another team's replaced",
        "another org's replaced",
    ],
)
def test_the_access_acted_for_is_the_strictest_and_never_looser_than_the_callers(
    outer: tuple[Any, ...] | None, accesses: tuple[Any, ...], expected: str
):
    if outer is None:
        assert access_to_act_for("user-1", "org-1", "team-1", *accesses) == expected
        return
    with acting_for(*outer):
        assert access_to_act_for("user-1", "org-1", "team-1", *accesses) == expected
