"""The lease table every kind of live transaction lease shares
(`backend.data.live_leases`); each kind's body is tested in tenancy_test.py."""

import asyncio
import gc
import weakref
from contextlib import asynccontextmanager
from contextvars import Context, ContextVar, copy_context

import pytest

from backend.data import lease_holder, live_leases
from backend.data.lease_holder import (
    LeaseHolder,
    LeaseRoutingUnavailable,
    WrongLeaseHolder,
    named_lease,
)
from backend.data.live_leases import LeaseReleased, LiveLeases
from backend.util.exceptions import ConflictError


@pytest.mark.asyncio
async def test_a_lease_is_held_until_released_and_released_once():
    leases = LiveLeases()

    lease_id, result = await _acquire(leases)

    assert result == "held"
    assert leases.is_active(lease_id)
    assert await leases.release(lease_id) is True
    assert not leases.is_active(lease_id)
    assert await leases.release(lease_id) is False
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_holder_starts_in_the_context_its_kind_of_lease_gives_it():
    """A holder can outlive the call that took its lease, so a kind of lease
    can start its holders without the caller's state; by default they start
    in a copy of the caller's context."""
    caller_state: ContextVar[str] = ContextVar("caller_state", default="none")
    caller_state.set("the caller's")

    def without_caller_state() -> Context:
        context = copy_context()
        context.run(caller_state.set, "none")
        return context

    seen: list[str] = []

    @asynccontextmanager
    async def body():
        seen.append(caller_state.get())
        yield "held"

    for leases in (LiveLeases(task_context=without_caller_state), LiveLeases()):
        lease_id, _ = await leases.acquire(
            body, timeout=5, task_name="test", log_name="Test lease"
        )
        assert await leases.release(lease_id) is True

    assert seen == ["none", "the caller's"]
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_lease_whose_holder_ended_is_not_active():
    """A holder can end before its lease is recorded, as when its body fails
    the moment it is granted. The record left behind doesn't read as active."""
    leases = LiveLeases()
    lease_id, _ = await _acquire(leases)
    release, holder = leases.held[lease_id]
    holder.cancel()
    await asyncio.gather(holder, return_exceptions=True)
    leases.held[lease_id] = (release, holder)

    assert not leases.is_active(lease_id)
    leases.held.clear()


@pytest.mark.asyncio
async def test_a_lease_whose_holder_ended_before_it_was_recorded_is_not_kept():
    """A holder that ends before its lease is recorded (here: an idle window
    of zero) leaves no record behind to leak."""
    leases = LiveLeases()

    lease_id, _ = await _acquire(leases, lease_id="named", idle_seconds=0)

    assert lease_id not in leases.held
    assert not leases.is_active(lease_id)
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_retried_acquire_of_a_named_lease_returns_the_same_lease():
    leases = LiveLeases()

    first, _ = await _acquire(leases, lease_id="named")
    again, result = await _acquire(leases, lease_id="named")

    assert (first, again, result) == ("named", "named", "held")
    assert len(live_leases.holders) == 1
    assert await leases.release("named") is True
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_retry_joins_an_acquire_still_in_progress():
    """An RPC retry that arrives while the first try is still waiting gets the
    same lease, not a second one."""
    leases = LiveLeases()
    gate = asyncio.Event()

    first = asyncio.create_task(_acquire(leases, lease_id="named", gate=gate))
    await _until(lambda: "named" in leases._pending)
    retry = asyncio.create_task(_acquire(leases, lease_id="named", gate=gate))
    await asyncio.sleep(0)
    # Still waiting with the first try, not answered from a held lease.
    assert not retry.done()
    assert "named" in leases._pending
    gate.set()

    assert await asyncio.wait_for(first, 5) == ("named", "held")
    assert await asyncio.wait_for(retry, 5) == ("named", "held")
    assert len(live_leases.holders) == 1
    assert await leases.release("named") is True


@pytest.mark.asyncio
async def test_a_release_before_the_acquire_refuses_it():
    """The caller gave up and its release overtook its acquire: the acquire is
    refused and nothing is held."""
    leases = LiveLeases()

    assert await leases.release("named") is False
    with pytest.raises(LeaseReleased):
        await _acquire(leases, lease_id="named")

    assert not leases.held
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_release_ends_an_acquire_still_waiting():
    """The caller gave up while its acquire was still waiting: the release ends
    the acquisition, and a retry joined to it, with LeaseReleased rather than
    a cancel, and nothing stays held."""
    leases = LiveLeases()
    gate = asyncio.Event()

    acquiring = asyncio.create_task(_acquire(leases, lease_id="named", gate=gate))
    await _until(lambda: "named" in leases._pending)
    retry = asyncio.create_task(_acquire(leases, lease_id="named", gate=gate))
    await asyncio.sleep(0)

    assert await leases.release("named") is False
    gate.set()
    for waiting in (acquiring, retry):
        with pytest.raises(LeaseReleased):
            await asyncio.wait_for(waiting, 5)
    await _until(lambda: not live_leases.holders)

    assert not leases.held
    assert not leases.is_active("named")


@pytest.mark.asyncio
async def test_a_retry_joined_to_an_acquire_that_times_out_times_out_too():
    """An acquire that isn't granted in time ends a retry joined to it with the
    same timeout, rather than a cancel the server would log as an error."""
    leases = LiveLeases()
    gate = asyncio.Event()

    first = asyncio.create_task(
        _acquire(leases, lease_id="named", gate=gate, timeout=0.2)
    )
    await _until(lambda: "named" in leases._pending)
    retry = asyncio.create_task(_acquire(leases, lease_id="named", gate=gate))
    await asyncio.sleep(0)

    for waiting in (first, retry):
        with pytest.raises(TimeoutError):
            await waiting
    await _until(lambda: not live_leases.holders)

    assert not leases.held


@pytest.mark.asyncio
async def test_an_acquire_that_times_out_alone_leaves_no_unread_error():
    """Nobody joined it, so nobody reads the timeout it leaves for joiners;
    that is no reason for asyncio to report an error."""
    loop = asyncio.get_running_loop()
    reports: list[str] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(
        lambda _loop, context: reports.append(context["message"])
    )
    leases = LiveLeases()
    try:
        acquiring = asyncio.ensure_future(
            _acquire(leases, lease_id="named", gate=asyncio.Event(), timeout=0.2)
        )
        await _until(lambda: "named" in leases._pending)
        ready = weakref.ref(leases._pending["named"][1])
        # Not pytest.raises: its record of the error would keep the acquire's
        # frames, and the future in them, alive past the collection below.
        try:
            await acquiring
        except TimeoutError:
            pass
        else:
            pytest.fail("a lease nobody let in was granted")
        del acquiring
        # Callbacks still queued on the loop hold the acquisition's future
        # until they run; only then can it be collected, and reported.
        for _ in range(3):
            await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(previous)

    assert ready() is None, "the future was never collected, so never reported"
    assert "Future exception was never retrieved" not in reports


def test_a_lease_its_caller_gave_up_on_is_a_conflict_not_a_failure():
    """The database manager answers a ConflictError with a 409 and a warning,
    and callers don't retry it: giving up on a lease logs no error."""
    assert issubclass(LeaseReleased, ConflictError)


@pytest.mark.asyncio
async def test_released_names_are_forgotten_once_their_memory_runs_out(mocker):
    """Each release forgets the names whose memory ran out, so a kind of lease
    nobody acquires by name doesn't keep every name it ever released. A name
    released again is remembered from its last release."""
    clock = [100.0]
    mocker.patch.object(live_leases, "monotonic", lambda: clock[0])
    leases = LiveLeases()

    await leases.release("first")
    clock[0] += 10
    await leases.release("second")
    clock[0] += 10
    await leases.release("first")
    clock[0] += live_leases.RELEASED_MEMORY_SECONDS - 5
    await leases.release("third")

    assert list(leases._released) == ["first", "third"]
    with pytest.raises(LeaseReleased):
        await _acquire(leases, lease_id="first")
    lease_id, _ = await _acquire(leases, lease_id="second")
    assert await leases.release(lease_id) is True


@pytest.mark.asyncio
async def test_a_lease_nobody_renews_ends_after_its_idle_window(mocker):
    """Renewing keeps a named lease held past its idle window; once renewals
    stop, it ends on its own and its body closes."""
    clock = [100.0]
    mocker.patch.object(live_leases, "monotonic", lambda: clock[0])
    leases = LiveLeases()
    closed = asyncio.Event()

    lease_id, _ = await _acquire(
        leases, lease_id="named", idle_seconds=0.05, closed=closed
    )
    _, holder = leases.held[lease_id]

    clock[0] += 1
    assert leases.is_active(lease_id)
    await asyncio.sleep(0.2)
    assert not holder.done()

    clock[0] += 1
    await asyncio.wait_for(holder, 5)

    assert closed.is_set()
    assert not leases.is_active(lease_id)
    assert not live_leases.holders


async def _acquire(
    leases: LiveLeases,
    *,
    lease_id: str | None = None,
    idle_seconds: float | None = None,
    gate: asyncio.Event | None = None,
    closed: asyncio.Event | None = None,
    timeout: float = 5,
) -> tuple[str, str]:
    @asynccontextmanager
    async def held():
        if gate is not None:
            await gate.wait()
        try:
            yield "held"
        finally:
            if closed is not None:
                closed.set()

    return await leases.acquire(
        held,
        timeout=timeout,
        task_name="test-lease",
        log_name="Test lease",
        lease_id=lease_id,
        idle_seconds=idle_seconds,
    )


async def _until(condition) -> None:
    for _ in range(100):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never held")


@pytest.mark.asyncio
async def test_a_call_about_a_lease_another_replica_holds_is_refused():
    """A database manager holds only its own leases: an acquire, renewal or
    release under a name for another replica is refused as misrouted, not
    answered as if the lease were gone."""
    leases = LiveLeases()
    elsewhere = named_lease(LeaseHolder(instance="another", address="10.0.0.6:8005"))

    with pytest.raises(WrongLeaseHolder):
        await _acquire(leases, lease_id=elsewhere)
    with pytest.raises(WrongLeaseHolder):
        await leases.release(elsewhere)
    with pytest.raises(WrongLeaseHolder):
        leases.is_active(elsewhere)
    assert not live_leases.holders


@pytest.mark.asyncio
async def test_a_replica_that_cant_be_routed_back_to_grants_no_lease(monkeypatch):
    monkeypatch.setattr(lease_holder, "_refusing_leases", True)

    with pytest.raises(LeaseRoutingUnavailable):
        await _acquire(LiveLeases())
    assert not live_leases.holders
