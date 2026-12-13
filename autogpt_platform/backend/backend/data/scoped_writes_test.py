"""A write on the database manager's list is checked in the call that makes
it (`backend.data.scoped_writes`): the scope the call names, the barrier for
it around the write, a refusal its clients never retry.

The probe below is served by the database manager's own wiring (its
middleware and error handlers) without the caller's context, as another
process would serve it, with the barrier stubbed: the database-backed side is
in `scoped_writes_db_test.py`."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import copy_context
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.data import acting_for as acting_for_module
from backend.data import scoped_writes, tenancy
from backend.data.acting_for import (
    ActingFor,
    acting_for,
    acting_for_headers,
    forget_acting_for,
)
from backend.data.checked_calls import after_the_check, in_a_checked_call
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.db_manager import SCOPED_WRITES, DatabaseManager
from backend.data.scoped_writes import ScopedWriteRefused, checked_in_call
from backend.util import service as service_module
from backend.util.exceptions import ScopeLocksBusyError
from backend.util.service import (
    EXPOSED_FLAG,
    AppServiceClient,
    expose,
    get_service_client,
)
from backend.util.service_auth import internal_auth_headers

_events: list[str] = []
# For the barrier and the write, in that order: whether each ran as a checked
# write (`backend.data.checked_calls`).
_checked: list[bool] = []


async def probe_write(value: int) -> int:
    _events.append(f"write {value}")
    _checked.append(in_a_checked_call())
    if value < 0:
        raise ValueError("A probe write fails on a negative value")
    return value * 2


async def probe_write_and_follow_up(value: int) -> int:
    """A write that starts slow work outside the database, as a debit that
    may top a balance up by charging a card does. 0 makes that work fail."""
    _events.append(f"write {value}")

    async def follow_up() -> None:
        _events.append(f"follow-up {value}")
        _checked.append(in_a_checked_call())
        if value == 0:
            raise RuntimeError("card declined")

    await after_the_check(follow_up)
    return value * 2


async def probe_write_through_the_barrier(value: int) -> int:
    """A write handed the barrier's own transaction for data, as code that
    joins it without saying what it borrows it for is: what it writes through
    it ends with that transaction."""
    async with tenancy._request_or_direct_transaction():
        _events.append(f"write {value} through the barrier")
    return value * 2


async def probe_write_in_a_nested_transaction(value: int) -> int:
    """The same, through a nested `live_request_transaction`."""
    async with tenancy.live_request_transaction():
        _events.append(f"write {value} through the barrier")
    return value * 2


async def probe_write_under_lock_only_borrows(value: int) -> int:
    """A write under barriers that borrow the barrier's transaction only for
    their locks, as a workflow's attachment barrier and a nested scope's check
    do: what they guard commits on its own connection."""
    async with tenancy._request_or_direct_transaction(borrow="locks"):
        async with tenancy.live_request_transaction(borrow="locks"):
            _events.append(f"write {value} under lock-only borrows")
    return value * 2


class _ProbeManager(DatabaseManager):
    """The database manager's app with the probe's writes, checked in their
    call."""

    probe_write = expose(checked_in_call(probe_write))
    probe_write_and_follow_up = expose(checked_in_call(probe_write_and_follow_up))
    probe_write_through_the_barrier = expose(
        checked_in_call(probe_write_through_the_barrier)
    )
    probe_write_in_a_nested_transaction = expose(
        checked_in_call(probe_write_in_a_nested_transaction)
    )
    probe_write_under_lock_only_borrows = expose(
        checked_in_call(probe_write_under_lock_only_borrows)
    )


class _ProbeClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _ProbeManager

    @classmethod
    def call_headers(cls) -> dict[str, str]:
        return acting_for_headers()

    probe_write = _ProbeManager.probe_write
    probe_write_and_follow_up = _ProbeManager.probe_write_and_follow_up
    probe_write_through_the_barrier = _ProbeManager.probe_write_through_the_barrier
    probe_write_in_a_nested_transaction = (
        _ProbeManager.probe_write_in_a_nested_transaction
    )
    probe_write_under_lock_only_borrows = (
        _ProbeManager.probe_write_under_lock_only_borrows
    )


def _calls(outcome: str, method: str = "probe_write") -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_scoped_write_calls_total",
            {"method": method, "outcome": outcome},
        )
        or 0.0
    )


class AnotherProcess(httpx.AsyncBaseTransport):
    """Answers from *app* the way another process would: the caller's own
    ``acting_for`` isn't there, only what the call carries. Keeps each
    answer's status. (`scoped_writes_db_test.py` serves the real database
    manager this way.)"""

    def __init__(self, app) -> None:
        async def without_the_callers_scope(scope, receive, send) -> None:
            context = copy_context()
            context.run(forget_acting_for)
            await asyncio.create_task(app(scope, receive, send), context=context)

        self.inner = httpx.ASGITransport(
            app=without_the_callers_scope, raise_app_exceptions=False
        )
        self.statuses: list[int] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        self.statuses.append(response.status_code)
        return response


@pytest.fixture
async def probe(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SimpleNamespace]:
    """The probe's retrying client, three quick attempts, and a barrier that
    answers each entry from ``answers``: True or False, or an error to
    raise. Once what ran inside it has finished, the barrier fails to end
    with each error in ``exit_errors``."""
    _events.clear()
    _checked.clear()
    answers: list[bool | BaseException] = []
    exit_errors: list[BaseException] = []

    @asynccontextmanager
    async def barrier(
        user_id: str, organization_id: str | None, team_id: str | None, access: str
    ) -> AsyncIterator[bool]:
        _events.append(f"barrier {user_id} {organization_id} {team_id} {access}")
        _checked.append(in_a_checked_call())
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        # The real barrier publishes the transaction it holds the scope's
        # locks in, for what runs on its task to join.
        shared = tenancy._RequestTransaction(tenancy.prisma, MagicMock())
        token = tenancy._active_live_request_transaction.set(shared)
        try:
            yield answer
        finally:
            tenancy._active_live_request_transaction.reset(token)
            shared.is_open = False
            _events.append("barrier ends")
        if exit_errors:
            raise exit_errors.pop(0)

    monkeypatch.setattr(scoped_writes, "live_resource_access_barrier", barrier)
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    monkeypatch.setattr(service_module, "api_comm_retry", 3)
    monkeypatch.setattr(service_module, "api_comm_max_wait", 0)
    transport = AnotherProcess(_ProbeManager().build_fastapi_app())
    client = get_service_client(_ProbeClient, request_retry=True)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url, headers=internal_auth_headers()
    )
    try:
        yield SimpleNamespace(
            client=client, answers=answers, exit_errors=exit_errors, transport=transport
        )
    finally:
        await inner.aclose()


async def test_a_write_that_names_no_scope_runs_as_it_is_and_is_counted(probe):
    """A close-out write, or a caller that names no scope yet: not a checked
    write, so whatever barrier it opens keeps what any other call's keeps."""
    before = _calls("unscoped")

    assert await probe.client.probe_write(1) == 2

    assert _events == ["write 1"]
    assert _checked == [False]
    assert _calls("unscoped") == before + 1


async def test_a_scoped_write_is_made_inside_the_barrier_for_its_scope(probe):
    """As a checked write: its barrier and the write take on the rule's own
    behaviour (`backend.data.checked_calls`)."""
    probe.answers.append(True)
    before = _calls("checked")

    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert await probe.client.probe_write(3) == 6

    assert _events == [
        "barrier user-1 org-1 team-1 execute",
        "write 3",
        "barrier ends",
    ]
    assert _checked == [True, True]
    assert _calls("checked") == before + 1


async def test_a_refused_write_is_never_made_and_never_asked_again(probe):
    """The refusal is the database manager's answer: the client raises it as
    the live-access loss its callers already handle, on the first attempt."""
    probe.answers.append(False)
    before = _calls("refused")

    with pytest.raises(ScopedWriteRefused) as refused:
        with acting_for("user-1", "org-1", "team-1", "create"):
            await probe.client.probe_write(4)

    assert isinstance(refused.value, LiveResourceAccessRevoked)
    assert _events == ["barrier user-1 org-1 team-1 create", "barrier ends"]
    assert probe.transport.statuses == [403]
    assert _calls("refused") == before + 1


async def test_a_lock_held_too_long_fails_the_attempt_and_is_asked_again(probe):
    """Past the lock wait a call outside a request allows, the attempt fails
    with a 503 its clients retry, and the next one writes."""
    probe.answers.extend([ScopeLocksBusyError("held"), True])

    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert await probe.client.probe_write(5) == 10

    assert _events == [
        "barrier user-1 org-1 team-1 execute",
        "barrier user-1 org-1 team-1 execute",
        "write 5",
        "barrier ends",
    ]
    assert probe.transport.statuses == [503, 200]


async def test_a_malformed_scope_fails_the_write_once(
    probe, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        _ProbeClient, "call_headers", classmethod(lambda cls: {"X-Acting-For": "?"})
    )

    with pytest.raises(ValueError, match="Malformed X-Acting-For header"):
        await probe.client.probe_write(6)

    assert _events == []
    assert probe.transport.statuses == [400]


@pytest.mark.parametrize(
    ("method", "write", "made"),
    [
        (
            "probe_write_and_follow_up",
            lambda client: client.probe_write_and_follow_up,
            ["write 8", "follow-up 8"],
        ),
        (
            "probe_write_under_lock_only_borrows",
            lambda client: client.probe_write_under_lock_only_borrows,
            ["write 8 under lock-only borrows"],
        ),
    ],
    ids=["with work it put off", "under barriers borrowing only for locks"],
)
async def test_a_write_whose_check_fails_to_end_answers_once_with_what_it_wrote(
    probe, method: str, write, made: list[str]
):
    """The write has happened, on its own connection, then ending its barrier
    failed, as when the barrier's transaction outlived its bound. The call
    answers with what the write returned and isn't sent again, which for a
    spend would debit it twice. The work it put off still runs, once. Barriers
    inside it that borrowed the transaction only for their locks leave it on
    its own connection all the same. The call is counted as checked and as
    overran."""
    probe.answers.append(True)
    probe.exit_errors.append(RuntimeError("Transaction already closed"))
    before = {outcome: _calls(outcome, method) for outcome in ("checked", "overran")}

    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert await write(probe.client)(8) == 16

    assert probe.transport.statuses == [200]
    assert [_events.count(event) for event in made] == [1] * len(made)
    assert {
        outcome: _calls(outcome, method) - before[outcome] for outcome in before
    } == {"checked": 1, "overran": 1}


@pytest.mark.parametrize(
    ("method", "write"),
    [
        (
            "probe_write_through_the_barrier",
            lambda client: client.probe_write_through_the_barrier,
        ),
        (
            "probe_write_in_a_nested_transaction",
            lambda client: client.probe_write_in_a_nested_transaction,
        ),
    ],
    ids=["its transaction", "a nested request transaction"],
)
async def test_a_write_through_the_barriers_transaction_fails_with_it(
    probe, monkeypatch: pytest.MonkeyPatch, method: str, write
):
    """A write handed the barrier's own transaction for data may have written
    through it, so when ending the barrier fails, what it wrote ended with the
    transaction. The call fails, rather than answering for a write that may
    not be there: counted as checked, not as an overrun."""
    monkeypatch.setattr(service_module, "api_comm_retry", 1)
    probe.answers.append(True)
    probe.exit_errors.append(RuntimeError("Transaction already closed"))
    before = {outcome: _calls(outcome, method) for outcome in ("checked", "overran")}

    with pytest.raises(RuntimeError, match="Transaction already closed"):
        with acting_for("user-1", "org-1", "team-1", "execute"):
            await write(probe.client)(8)

    assert probe.transport.statuses == [500]
    assert _events.count("write 8 through the barrier") == 1
    assert {
        outcome: _calls(outcome, method) - before[outcome] for outcome in before
    } == {"checked": 1, "overran": 0}


async def test_a_write_that_fails_inside_its_check_is_answered_as_failed(probe):
    """Only a write that has returned is answered when its barrier fails to
    end: one that raised is answered with its own error."""
    probe.answers.append(True)
    probe.exit_errors.append(RuntimeError("Transaction already closed"))
    before = _calls("overran")

    with pytest.raises(ValueError, match="negative value"):
        with acting_for("user-1", "org-1", "team-1", "execute"):
            await probe.client.probe_write(-1)

    assert probe.transport.statuses == [400]
    assert _events.count("write -1") == 1
    assert _calls("overran") == before


async def test_a_lock_still_held_is_asked_again_only_a_few_times(
    probe, monkeypatch: pytest.MonkeyPatch
):
    """A change stuck holding the scope's locks fails the write after a few
    tries, rather than the write retrying for the whole budget, each try
    holding one of the database manager's slots while it waits."""
    monkeypatch.setattr(service_module, "api_comm_retry", 10)
    probe.answers.extend([ScopeLocksBusyError("held")] * 10)

    with pytest.raises(ScopeLocksBusyError):
        with acting_for("user-1", "org-1", "team-1", "execute"):
            await probe.client.probe_write(5)

    assert service_module.SCOPE_LOCKS_BUSY_ATTEMPTS == 3
    assert probe.transport.statuses == [503, 503, 503]
    assert _events.count("write 5") == 0


async def test_work_a_write_puts_off_runs_once_its_barrier_has_let_go(probe):
    """Slow work outside the database waits until the barrier has let go, so
    its bounds never cut it off, and runs before the call answers, as any
    other call's work, not as a checked write."""
    probe.answers.append(True)

    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert await probe.client.probe_write_and_follow_up(7) == 14

    assert _events == [
        "barrier user-1 org-1 team-1 execute",
        "write 7",
        "barrier ends",
        "follow-up 7",
    ]
    assert _checked == [True, False]


async def test_work_put_off_that_fails_never_fails_the_write(probe):
    """The write has happened by then: failing the call would have its
    client ask again, and write it twice."""
    probe.answers.append(True)

    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert await probe.client.probe_write_and_follow_up(0) == 0

    assert _events[-2:] == ["barrier ends", "follow-up 0"]
    assert probe.transport.statuses == [200]


async def test_work_from_a_write_that_names_no_scope_runs_at_once(probe):
    assert await probe.client.probe_write_and_follow_up(3) == 6

    assert _events == ["write 3", "follow-up 3"]


async def test_a_scope_with_no_organization_is_counted_apart(probe):
    """No change can end access where there is no organization, so nothing
    was checked: it isn't counted as checked."""
    probe.answers.append(True)
    checked, no_org = _calls("checked"), _calls("no_org")

    with acting_for("user-1", None, None, "execute"):
        assert await probe.client.probe_write(2) == 4

    assert (_calls("checked"), _calls("no_org")) == (checked, no_org + 1)


def test_the_writes_checked_in_their_call_are_these():
    """Pinned, by the names the database manager exposes them under: a write
    renamed or dropped can't leave the check unnoticed."""
    assert SCOPED_WRITES == {
        "upsert_execution_output",
        "spend_credits",
        "spend_org_credits",
        "create_activity_event",
        "append_expert_run_message",
        "add_chat_message",
        "add_chat_messages_batch",
        "update_chat_session_title",
        "enqueue_background_followup",
        "create_workspace_file",
        "publish_workspace_skill_file",
        "soft_delete_workspace_file",
        "create_graph_in_library",
        "update_graph_in_library",
        "create_library_agent",
        "create_preset",
        "setup_triggered_preset",
        "update_triggered_preset",
        "delete_preset_with_webhook_cleanup",
        "create_folder",
        "update_folder",
        "move_folder",
        "delete_folder",
        "bulk_move_agents_to_folder",
    }


def test_a_write_checked_in_its_call_is_a_coroutine_function():
    """The barrier is held across the write, which only an awaited call can
    be inside."""

    def sync_write(value: int) -> int:
        return value

    with pytest.raises(TypeError, match="sync_write can't be checked"):
        checked_in_call(sync_write)


@pytest.mark.parametrize("name", sorted(SCOPED_WRITES))
async def test_each_listed_write_is_served_and_checked_in_its_call(
    name: str, monkeypatch: pytest.MonkeyPatch
):
    """Served under its own name, and refused before it runs when the scope
    its call names says no: called with no arguments at all, it never gets
    as far as needing them."""

    @asynccontextmanager
    async def refusing(*_scope) -> AsyncIterator[bool]:
        yield False

    monkeypatch.setattr(scoped_writes, "live_resource_access_barrier", refusing)
    method = vars(DatabaseManager)[name]
    token = acting_for_module._call_scope_header.set(
        ActingFor(
            user_id="user-1", organization_id="org-1", team_id=None, access="create"
        ).model_dump_json()
    )
    try:
        with pytest.raises(ScopedWriteRefused):
            await method()
    finally:
        acting_for_module._call_scope_header.reset(token)

    assert getattr(method, EXPOSED_FLAG) is True
    assert method.__name__ == name
