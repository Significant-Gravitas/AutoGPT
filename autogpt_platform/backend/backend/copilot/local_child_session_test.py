"""A chat started by another chat runs where its parent runs."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from .local_child_session import (
    ChildRuntime,
    LocalRuntimeUnavailable,
    child_runtime,
    same_runtime,
)
from .model import CloudExecutionTargetMetadata, LocalExecutionTargetMetadata
from .tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
)

_MOD = "backend.copilot.local_child_session"


def _local(grant: str = "parent-grant", fingerprint: str = "a" * 64):
    return LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="dir-1",
        allowed_root="/work",
        root_fingerprint=fingerprint,
        root_grant=grant,
        revision=1,
    )


def _chat(target, session_id: str = "parent-1") -> MagicMock:
    chat = MagicMock()
    chat.session_id = session_id
    chat.metadata.execution_target = target
    return chat


def _binding(session_id: str, **updates) -> MachineSessionBinding:
    values = {
        "session_id": session_id,
        "allowed_root": "/work",
        "fingerprint": "a" * 64,
        "revision": 1,
        "root_grant": "child-grant",
    }
    values.update(updates)
    return MachineSessionBinding(**values)


@pytest.fixture
def machine():
    attach = AsyncMock(side_effect=lambda *a, **kw: _binding(kw["session_id"]))
    detach = AsyncMock()
    presence = MagicMock()
    presence.hello = {"capabilities": ["directory_browse", "attach_from_parent"]}
    with (
        patch(f"{_MOD}.is_local_executor_enabled", AsyncMock(return_value=True)),
        patch(f"{_MOD}.get_machine_presence", AsyncMock(return_value=presence)),
        patch(f"{_MOD}.attach_child_machine_session", attach),
        patch(f"{_MOD}.detach_machine_session", detach),
    ):
        yield MagicMock(attach=attach, detach=detach, presence=presence)


@pytest.mark.asyncio
async def test_a_cloud_parent_gives_a_cloud_child_and_touches_no_computer(machine):
    for target in (None, CloudExecutionTargetMetadata()):
        async with child_runtime("user-1", _chat(target)) as runtime:
            assert runtime == ChildRuntime()
    machine.attach.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_local_parent_gives_a_child_in_the_same_folder_with_its_own_grant(
    machine,
):
    parent = _chat(_local())
    async with child_runtime("user-1", parent) as runtime:
        assert runtime.session_id is not None
        child = runtime.execution_target
        assert isinstance(child, LocalExecutionTargetMetadata)
        assert child.machine_id == "machine-1"
        assert child.directory_ref == "dir-1"
        assert child.allowed_root == "/work"
        assert child.root_grant == "child-grant"
        assert child.revision == 1
        machine.detach.assert_not_awaited()

    kwargs = machine.attach.await_args.kwargs
    assert kwargs["session_id"] == runtime.session_id
    assert kwargs["parent_session_id"] == "parent-1"
    assert kwargs["parent_root_grant"] == "parent-grant"
    # The child is detached again; its turns restore it from its own grant.
    machine.detach.assert_awaited_once_with(machine.presence, runtime.session_id)


@pytest.mark.asyncio
async def test_each_child_gets_its_own_session_id(machine):
    parent = _chat(_local())
    async with child_runtime("user-1", parent) as first:
        pass
    async with child_runtime("user-1", parent) as second:
        pass
    assert first.session_id != second.session_id


@pytest.mark.asyncio
async def test_the_child_is_detached_when_creating_its_chat_fails(machine):
    with pytest.raises(RuntimeError):
        async with child_runtime("user-1", _chat(_local())):
            raise RuntimeError("could not save the chat")
    machine.detach.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled_during", ["creation", "detach"])
async def test_a_cancelled_open_leaves_no_saved_child(machine, cancelled_during):
    if cancelled_during == "detach":
        machine.detach.side_effect = asyncio.CancelledError
    delete = AsyncMock()
    with patch(f"{_MOD}.delete_chat_session", delete):
        with pytest.raises(asyncio.CancelledError):
            async with child_runtime("user-1", _chat(_local())) as runtime:
                if cancelled_during == "creation":
                    raise asyncio.CancelledError
    delete.assert_awaited_once_with(runtime.session_id, "user-1")
    machine.detach.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_child_that_opened_is_kept(machine):
    delete = AsyncMock()
    with patch(f"{_MOD}.delete_chat_session", delete):
        async with child_runtime("user-1", _chat(_local())):
            pass
    delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_cleanup_does_not_hide_why_the_open_failed(machine):
    delete = AsyncMock(side_effect=RuntimeError("database is down"))
    with patch(f"{_MOD}.delete_chat_session", delete):
        with pytest.raises(ValueError):
            async with child_runtime("user-1", _chat(_local())):
                raise ValueError("could not save the chat")
    delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [MachineNotConnectedError("X", "off"), MachineConnectionStaleError("X", "old")],
)
async def test_an_offline_computer_refuses_and_never_falls_back_to_the_cloud(
    machine, error
):
    with patch(f"{_MOD}.get_machine_presence", AsyncMock(side_effect=error)):
        with pytest.raises(LocalRuntimeUnavailable) as raised:
            async with child_runtime("user-1", _chat(_local())):
                pytest.fail("a child must not be created")
    assert "isn't connected" in str(raised.value)
    assert raised.value.retry
    machine.attach.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_feature_being_off_refuses(machine):
    with patch(f"{_MOD}.is_local_executor_enabled", AsyncMock(return_value=False)):
        with pytest.raises(LocalRuntimeUnavailable):
            async with child_runtime("user-1", _chat(_local())):
                pytest.fail("a child must not be created")
    machine.attach.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refused_grant_says_the_folder_moved_and_is_not_retryable(machine):
    machine.attach.side_effect = MachineControlError(
        "ROOT_GRANT_INVALID", "no", refused=True
    )
    with pytest.raises(LocalRuntimeUnavailable) as raised:
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    assert "moved or replaced" in str(raised.value)
    assert not raised.value.retry
    # The computer said no, so there is nothing to undo.
    machine.detach.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_app_that_does_not_know_the_request_asks_for_an_update(machine):
    machine.presence.hello = {"capabilities": ["directory_browse"]}
    with pytest.raises(LocalRuntimeUnavailable) as raised:
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    assert "Update the app" in str(raised.value)
    assert not raised.value.retry
    machine.attach.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_app_that_rejects_the_payload_asks_for_an_update(machine):
    machine.attach.side_effect = MachineControlError(
        "INVALID_REQUEST", "unknown field", refused=True
    )
    with pytest.raises(LocalRuntimeUnavailable) as raised:
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    assert "Update the app" in str(raised.value)
    assert not raised.value.retry


@pytest.mark.asyncio
async def test_an_unanswered_attach_is_undone_in_case_it_happened(machine):
    machine.attach.side_effect = MachineControlError("MACHINE_REQUEST_TIMEOUT", "slow")
    with pytest.raises(LocalRuntimeUnavailable) as raised:
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    assert raised.value.retry
    assert "Try again" in str(raised.value)
    machine.detach.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_folder_that_did_not_answer_is_retryable(machine):
    machine.attach.side_effect = MachineControlError(
        "DIRECTORY_UNAVAILABLE",
        "slow share",
        details={"reason": "not_answering"},
        refused=True,
    )
    with pytest.raises(LocalRuntimeUnavailable) as raised:
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    assert raised.value.retry
    assert "did not answer" in str(raised.value)


@pytest.mark.asyncio
async def test_an_overloaded_computer_is_retryable(machine):
    machine.attach.side_effect = MachineControlError(
        "SHIM_OVERLOADED", "busy", refused=True
    )
    with pytest.raises(LocalRuntimeUnavailable) as raised:
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    assert raised.value.retry
    assert "busy" in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("updates", [{"revision": 2}, {"session_id": "someone-else"}])
async def test_a_binding_for_another_chat_or_revision_is_refused(machine, updates):
    machine.attach.side_effect = lambda *a, **kw: _binding(
        **{"session_id": kw["session_id"], **updates}
    )
    with pytest.raises(LocalRuntimeUnavailable):
        async with child_runtime("user-1", _chat(_local())):
            pytest.fail("a child must not be created")
    machine.detach.assert_awaited_once()


def test_an_existing_chat_must_run_where_the_parent_runs():
    local = _chat(_local())
    assert same_runtime(local, _chat(_local(grant="other-grant")))
    assert not same_runtime(local, _chat(CloudExecutionTargetMetadata()))
    assert not same_runtime(local, _chat(_local(fingerprint="b" * 64)))
    cloud = _chat(CloudExecutionTargetMetadata())
    assert same_runtime(cloud, _chat(CloudExecutionTargetMetadata()))
    assert not same_runtime(cloud, local)
