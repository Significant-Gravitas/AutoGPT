"""A write on the database manager's list is checked in the call that makes
it (`backend.data.scoped_writes`): the scope the call names, the barrier for
it around the write, a refusal its clients never retry.

The probe below is served by the database manager's own wiring (its
middleware and error handlers) without the caller's context, as another
process would serve it, with the barrier stubbed: the database-backed side is
in `scoped_writes_db_test.py`."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import copy_context
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.data import acting_for as acting_for_module
from backend.data import scoped_writes
from backend.data.acting_for import (
    ActingFor,
    acting_for,
    acting_for_headers,
    forget_acting_for,
)
from backend.data.checked_calls import (
    after_the_check,
    in_a_checked_call,
    transaction_overran,
)
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.db_manager import (
    SCOPED_WRITES,
    WRITES_CHECKED_WHERE_THEY_WRITE,
    DatabaseManager,
)
from backend.data.scoped_writes import (
    ScopedWriteRefused,
    checked_in_call,
    checked_writes,
    checks_where_it_writes,
    refuse_without_access,
)
from backend.util import service as service_module
from backend.util.exceptions import NotAuthorizedError, ScopeLocksBusyError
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


async def probe_write_after_an_overrun(value: int) -> int:
    """A write one of whose transactions failed to end after the work it
    guarded had returned, as one a barrier inside the write opens can, and
    recorded that on the call (`transaction_overran`); then it writes, as
    `probe_write` does."""
    transaction_overran(RuntimeError("Transaction already closed"))
    return await probe_write(value)


async def probe_slow_write(value: int) -> int:
    """A write that checks itself where it writes: slow work outside the
    database before its barrier, as a token refresh or a webhook's
    registration is, its write inside it, and work put off until after it,
    as a webhook's deregistration is."""
    _events.append(f"slow work {value}")
    _checked.append(in_a_checked_call())

    async def follow_up() -> None:
        _events.append(f"follow-up {value}")

    async with checked_writes("writer-1", "org-1", "team-1", "create"):
        _events.append(f"write {value}")
        _checked.append(in_a_checked_call())
        await after_the_check(follow_up)
    return value * 2


async def probe_prechecked_write(value: int) -> int:
    """`probe_slow_write`, after a plain check, with no lock, that its caller
    may still make it, as a webhook's setup makes before registering one
    (`refuse_without_access`)."""
    await refuse_without_access("writer-1", "org-1", "team-1", "create")
    return await probe_slow_write(value)


async def probe_unchecked_write(value: int) -> int:
    """A write served as checking itself where it writes that answers without
    taking its barrier, as one would once a change dropped its
    `checked_writes`."""
    _events.append(f"write {value}")
    return value


class _ProbeManager(DatabaseManager):
    """The database manager's app with the probe's writes, checked in their
    call, or where they write."""

    probe_write = expose(checked_in_call(probe_write))
    probe_write_and_follow_up = expose(checked_in_call(probe_write_and_follow_up))
    probe_write_after_an_overrun = expose(checked_in_call(probe_write_after_an_overrun))
    probe_slow_write = expose(checks_where_it_writes(probe_slow_write))
    probe_prechecked_write = expose(checks_where_it_writes(probe_prechecked_write))
    probe_unchecked_write = expose(checks_where_it_writes(probe_unchecked_write))


class _ProbeClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _ProbeManager

    @classmethod
    def call_headers(cls) -> dict[str, str]:
        return acting_for_headers()

    probe_write = _ProbeManager.probe_write
    probe_write_and_follow_up = _ProbeManager.probe_write_and_follow_up
    probe_write_after_an_overrun = _ProbeManager.probe_write_after_an_overrun
    probe_slow_write = _ProbeManager.probe_slow_write
    probe_prechecked_write = _ProbeManager.probe_prechecked_write
    probe_unchecked_write = _ProbeManager.probe_unchecked_write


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
    raise. Once what ran inside it has returned, the barrier records each
    error in ``overruns`` on the call, as a transaction of its that failed to
    end then would (`transaction_overran`), and then fails to end with each
    error in ``exit_errors``. A plain check, with no lock, answers each from
    ``plain_answers``."""
    _events.clear()
    _checked.clear()
    answers: list[bool | BaseException] = []
    plain_answers: list[bool] = []
    overruns: list[Exception] = []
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
        try:
            yield answer
        finally:
            _events.append("barrier ends")
        for error in overruns:
            transaction_overran(error)
        overruns.clear()
        if exit_errors:
            raise exit_errors.pop(0)

    async def plain_check(
        user_id: str, organization_id: str | None, team_id: str | None, access: str
    ) -> bool:
        _events.append(f"plain check {user_id} {organization_id} {team_id} {access}")
        return plain_answers.pop(0)

    monkeypatch.setattr(scoped_writes, "live_resource_access_barrier", barrier)
    monkeypatch.setattr(scoped_writes, "has_live_resource_access", plain_check)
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
            client=client,
            answers=answers,
            plain_answers=plain_answers,
            overruns=overruns,
            exit_errors=exit_errors,
            transport=transport,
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


async def test_a_write_whose_transaction_overran_answers_once_with_what_it_wrote(
    probe, caplog: pytest.LogCaptureFixture
):
    """The write has happened, on its own connection, then ending a
    transaction it opened failed after the work it guarded had returned, as
    when the check's transaction outlived its bound, and the transaction
    recorded that on the call (`backend.data.tenancy.live_request_transaction`).
    The call answers with what the write returned and isn't sent again, which
    for a spend would debit it twice. The work it put off still runs, once,
    and the call is counted as checked and as overran, its failure logged as
    an error."""
    probe.answers.append(True)
    probe.overruns.append(RuntimeError("Transaction already closed"))
    method = "probe_write_and_follow_up"
    before = {outcome: _calls(outcome, method) for outcome in ("checked", "overran")}

    with acting_for("user-1", "org-1", "team-1", "execute"):
        assert await probe.client.probe_write_and_follow_up(8) == 16

    assert probe.transport.statuses == [200]
    assert (_events.count("write 8"), _events.count("follow-up 8")) == (1, 1)
    assert {
        outcome: _calls(outcome, method) - before[outcome] for outcome in before
    } == {"checked": 1, "overran": 1}
    assert [
        record.levelname
        for record in caplog.records
        if "ending a transaction it opened failed" in record.getMessage()
    ] == ["ERROR"]


async def test_a_barrier_that_fails_to_end_fails_the_call(
    probe, monkeypatch: pytest.MonkeyPatch
):
    """The check doesn't decide which failures are the call's: a barrier that
    fails to end fails it. Only a transaction that recorded its failure on the
    call lets the call answer, which it does when it was never handed out for
    data (`backend.data.tenancy.live_request_transaction`)."""
    monkeypatch.setattr(service_module, "api_comm_retry", 1)
    probe.answers.append(True)
    probe.exit_errors.append(RuntimeError("Transaction already closed"))
    before = {outcome: _calls(outcome) for outcome in ("checked", "overran")}

    with pytest.raises(RuntimeError, match="Transaction already closed"):
        with acting_for("user-1", "org-1", "team-1", "execute"):
            await probe.client.probe_write(8)

    assert probe.transport.statuses == [500]
    assert _events.count("write 8") == 1
    assert {outcome: _calls(outcome) - before[outcome] for outcome in before} == {
        "checked": 1,
        "overran": 0,
    }


async def test_an_overrun_before_a_write_that_fails_is_still_counted(probe):
    """A transaction inside the write recorded that it failed to end, then
    the write itself failed: the call fails with the write's own error, and
    the recorded failure is still logged and counted, never lost."""
    probe.answers.append(True)
    method = "probe_write_after_an_overrun"
    before = {outcome: _calls(outcome, method) for outcome in ("checked", "overran")}

    with pytest.raises(ValueError, match="negative value"):
        with acting_for("user-1", "org-1", "team-1", "execute"):
            await probe.client.probe_write_after_an_overrun(-1)

    assert probe.transport.statuses == [400]
    assert {
        outcome: _calls(outcome, method) - before[outcome] for outcome in before
    } == {"checked": 1, "overran": 1}


async def test_a_write_that_fails_inside_its_check_is_answered_as_failed(probe):
    """A write that raised is answered with its own error, whatever happens as
    its barrier ends."""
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
        "update_chat_session",
        "update_chat_message_stamps",
        "update_chat_message_tool_calls",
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
        "create_routine",
        "enable_routine",
        "disable_routine",
        "update_soul_if_current",
        "update_soul_fields_if_current",
        "add_expert_skill_name",
        "add_expert_skill_names",
        "remove_expert_skill_name",
    }


def test_a_write_checked_in_its_call_is_a_coroutine_function():
    """The barrier is held across the write, which only an awaited call can
    be inside."""

    def sync_write(value: int) -> int:
        return value

    with pytest.raises(TypeError, match="sync_write can't be checked"):
        checked_in_call(sync_write)


async def test_a_write_that_checks_itself_does_its_slow_work_outside_the_check(
    probe,
):
    """Its slow work runs before its barrier and holds none of the scope's
    locks: not a checked write. The barrier it takes around its write runs
    inside the scope's, as the call's check, counted, and what it put off
    runs once both have let go."""
    probe.answers.extend([True, True])
    before = _calls("checked", "probe_slow_write")

    with acting_for("user-1", "org-1", "team-1", "create"):
        assert await probe.client.probe_slow_write(3) == 6

    assert {
        "events": _events,
        "checked": _checked,
        "counted": _calls("checked", "probe_slow_write") - before,
    } == {
        "events": [
            "slow work 3",
            "barrier user-1 org-1 team-1 create",
            "barrier writer-1 org-1 team-1 create",
            "write 3",
            "barrier ends",
            "barrier ends",
            "follow-up 3",
        ],
        "checked": [False, True, True, True],
        "counted": 1,
    }


async def test_a_write_that_checks_itself_is_refused_at_its_barrier(probe):
    """Refused when it reaches its barrier: its write is never made, and the
    refusal is final, never asked again. What it did before is its own to
    undo, as a webhook's setup deregisters what it registered."""
    probe.answers.append(False)
    before = _calls("refused", "probe_slow_write")

    with pytest.raises(LiveResourceAccessRevoked):
        with acting_for("user-1", "org-1", "team-1", "create"):
            await probe.client.probe_slow_write(3)

    assert {
        "events": _events,
        "answers": probe.transport.statuses,
        "refused": _calls("refused", "probe_slow_write") - before,
    } == {
        "events": [
            "slow work 3",
            "barrier user-1 org-1 team-1 create",
            "barrier ends",
        ],
        "answers": [403],
        "refused": 1,
    }


async def test_a_write_that_checks_itself_named_with_no_scope_takes_its_barrier_alone(
    probe,
):
    """A close-out, or a caller that names no scope yet: its barrier is the one
    it has always taken, and nothing in it runs as a checked write."""
    probe.answers.append(True)
    before = _calls("unscoped", "probe_slow_write")

    assert await probe.client.probe_slow_write(3) == 6

    assert {
        "events": _events,
        "checked": _checked,
        "counted": _calls("unscoped", "probe_slow_write") - before,
    } == {
        "events": [
            "slow work 3",
            "barrier writer-1 org-1 team-1 create",
            "write 3",
            "follow-up 3",
            "barrier ends",
        ],
        "checked": [False, False, False],
        "counted": 1,
    }


async def test_a_caller_already_gone_is_refused_as_its_call_before_any_slow_work(
    probe,
):
    """The write's plain check before its slow work finds the access its
    call names gone: the refusal is the call's, final and counted, as it
    would be at the barrier. No slow work starts, and no barrier is taken."""
    probe.plain_answers.extend([False])
    before = _calls("refused", "probe_prechecked_write")

    with pytest.raises(LiveResourceAccessRevoked):
        with acting_for("user-1", "org-1", "team-1", "create"):
            await probe.client.probe_prechecked_write(3)

    assert {
        "events": _events,
        "answers": probe.transport.statuses,
        "refused": _calls("refused", "probe_prechecked_write") - before,
    } == {
        "events": ["plain check user-1 org-1 team-1 create"],
        "answers": [403],
        "refused": 1,
    }


async def test_a_call_naming_the_writes_own_scope_is_read_once(probe):
    """The scope the call names is the one the write asks for: one plain
    read answers both, and the write goes on."""
    probe.plain_answers.extend([True])
    probe.answers.extend([True, True])

    with acting_for("writer-1", "org-1", "team-1", "create"):
        assert await probe.client.probe_prechecked_write(3) == 6

    assert [event for event in _events if event.startswith("plain check")] == [
        "plain check writer-1 org-1 team-1 create"
    ]


async def test_a_call_whose_scope_is_gone_is_refused_whatever_the_write_allows(
    probe, monkeypatch: pytest.MonkeyPatch
):
    """The write's own arguments still allow it, but the access its call
    names is gone: refused as the call's, final and counted, before any slow
    work, as its barrier's check would refuse it."""

    async def by_user(
        user_id: str, organization_id: str | None, team_id: str | None, access: str
    ) -> bool:
        _events.append(f"plain check {user_id}")
        return user_id == "writer-1"

    monkeypatch.setattr(scoped_writes, "has_live_resource_access", by_user)
    before = _calls("refused", "probe_prechecked_write")

    with pytest.raises(LiveResourceAccessRevoked):
        with acting_for("user-1", "org-1", "team-1", "create"):
            await probe.client.probe_prechecked_write(3)

    assert {
        "events": _events,
        "answers": probe.transport.statuses,
        "refused": _calls("refused", "probe_prechecked_write") - before,
    } == {"events": ["plain check user-1"], "answers": [403], "refused": 1}


async def test_a_write_that_answers_without_its_check_is_reported(
    probe, caplog: pytest.LogCaptureFixture
):
    """A write served as checking itself where it writes answers without
    taking its barrier, though its call named a scope: nothing checked it.
    It is counted and logged as unchecked."""
    before = _calls("unchecked", "probe_unchecked_write")

    with caplog.at_level(logging.ERROR, logger=scoped_writes.__name__):
        with acting_for("user-1", "org-1", "team-1", "create"):
            answer = await probe.client.probe_unchecked_write(3)

    assert {
        "answer": answer,
        "unchecked": _calls("unchecked", "probe_unchecked_write") - before,
        "logged": [
            record.getMessage()
            for record in caplog.records
            if record.name == scoped_writes.__name__
        ],
    } == {
        "answer": 3,
        "unchecked": 1,
        "logged": ["probe_unchecked_write answered without making its check"],
    }


@pytest.mark.parametrize(
    "names_a_scope, plain_answers",
    [(True, [True, False]), (False, [False])],
    ids=["a scope that keeps its access", "no scope"],
)
async def test_a_write_its_caller_may_not_make_is_refused_as_the_write(
    probe, names_a_scope: bool, plain_answers: list[bool]
):
    """The access the write needs is missing, but not the one its call
    names, or the call names none: refused before any slow work as the
    write's own barrier refuses, not as a lost access, and not counted as
    the call's refusal."""
    probe.plain_answers.extend(plain_answers)
    before = _calls("refused", "probe_prechecked_write")

    with pytest.raises(NotAuthorizedError, match="scope is inactive") as refused:
        if names_a_scope:
            with acting_for("user-1", "org-1", "team-1", "execute"):
                await probe.client.probe_prechecked_write(3)
        else:
            await probe.client.probe_prechecked_write(3)

    assert {
        "lost access": isinstance(refused.value, LiveResourceAccessRevoked),
        "slow work": "slow work 3" in _events,
        "plain checks": len(_events),
        "refused": _calls("refused", "probe_prechecked_write") - before,
    } == {
        "lost access": False,
        "slow work": False,
        "plain checks": len(plain_answers),
        "refused": 0,
    }


def test_the_writes_checked_where_they_write_are_these_and_listed():
    """Pinned: each is on the list, and is served checked where it writes."""
    assert WRITES_CHECKED_WHERE_THEY_WRITE == {
        "create_graph_in_library",
        "update_graph_in_library",
        "setup_triggered_preset",
        "update_triggered_preset",
        "delete_preset_with_webhook_cleanup",
        "enable_routine",
        "disable_routine",
    }
    assert WRITES_CHECKED_WHERE_THEY_WRITE <= SCOPED_WRITES


@pytest.mark.parametrize(
    "name", sorted(SCOPED_WRITES - WRITES_CHECKED_WHERE_THEY_WRITE)
)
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
