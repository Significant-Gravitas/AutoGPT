"""A chat started by another chat runs where its parent runs."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.local_executor.organization import OrganizationRule

from .local_child_session import (
    ChildRuntime,
    LocalRuntimeUnavailable,
    child_runtime,
    missing_folders_note,
    same_runtime,
)
from .model import (
    CloudExecutionTargetMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
)
from .tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
)

_MOD = "backend.copilot.local_child_session"
_ORG_RULE = "backend.api.features.local_executor.organization.organization_rule"


def _local(grant: str = "parent-grant", fingerprint: str = "a" * 64):
    return LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="dir-1",
        allowed_root="/work",
        root_fingerprint=fingerprint,
        root_grant=grant,
        revision=1,
    )


def _extra(folder_id: str = "f1", fingerprint: str = "c" * 64):
    return LocalFolderGrant(
        folder_id=folder_id,
        directory_ref=f"dir-{folder_id}",
        allowed_root=f"/data/{folder_id}",
        root_fingerprint=fingerprint,
        root_grant=f"parent-grant-{folder_id}",
    )


def _chat(target, session_id: str = "parent-1", folders=()) -> MagicMock:
    chat = MagicMock()
    chat.session_id = session_id
    chat.organization_id = None
    chat.metadata.execution_target = target
    chat.metadata.local_folders = list(folders)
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
        patch(f"{_MOD}.delete_chat_session", AsyncMock()) as delete,
        # Nothing stored: the parent's own list stands.
        patch(f"{_MOD}.get_chat_session_metadata", AsyncMock(return_value=None)) as get,
    ):
        yield MagicMock(
            attach=attach,
            detach=detach,
            delete=delete,
            stored=get,
            presence=presence,
        )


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
    with pytest.raises(asyncio.CancelledError):
        async with child_runtime("user-1", _chat(_local())) as runtime:
            if cancelled_during == "creation":
                raise asyncio.CancelledError
    machine.delete.assert_awaited_once_with(runtime.session_id, "user-1")
    machine.detach.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_child_that_opened_is_kept(machine):
    async with child_runtime("user-1", _chat(_local())):
        pass
    machine.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_cleanup_does_not_hide_why_the_open_failed(machine):
    machine.delete.side_effect = RuntimeError("database is down")
    with pytest.raises(ValueError):
        async with child_runtime("user-1", _chat(_local())):
            raise ValueError("could not save the chat")
    machine.delete.assert_awaited_once()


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


async def _same(parent, child) -> bool:
    return await same_runtime("user-1", parent, child)


@pytest.mark.asyncio
async def test_an_existing_chat_must_run_where_the_parent_runs(machine):
    local = _chat(_local())
    assert await _same(local, _chat(_local(grant="other-grant")))
    assert not await _same(local, _chat(CloudExecutionTargetMetadata()))
    assert not await _same(local, _chat(_local(fingerprint="b" * 64)))
    cloud = _chat(CloudExecutionTargetMetadata())
    assert await _same(cloud, _chat(CloudExecutionTargetMetadata()))
    assert not await _same(cloud, local)


@pytest.mark.asyncio
async def test_an_existing_chat_may_hold_no_folder_its_parent_does_not(machine):
    one = _chat(_local(), folders=[_extra()])
    both = _chat(_local(), folders=[_extra(), _extra("f2", "d" * 64)])
    assert await _same(one, _chat(_local(), folders=[_extra("f2")]))
    assert await _same(both, one)
    assert await _same(one, _chat(_local()))
    assert not await _same(one, both)
    assert not await _same(_chat(_local()), one)
    assert not await _same(one, _chat(_local(), folders=[_extra("f1", "d" * 64)]))


@pytest.mark.asyncio
async def test_folders_changed_during_the_parents_turn_count(machine):
    """The running turn still holds the list it set up with."""
    parent = _chat(_local(), folders=[_extra("f1")])
    machine.stored.return_value = _chat(_local(), folders=[_extra("f2", "d" * 64)])
    assert await _same(parent, _chat(_local(), folders=[_extra("f2", "d" * 64)]))
    assert not await _same(parent, _chat(_local(), folders=[_extra("f1")]))

    with patch(
        f"{_MOD}.update_session_local_folders",
        AsyncMock(side_effect=lambda _id, _user, change: change([])),
    ):
        async with child_runtime("user-1", parent):
            pass

    assert [c.kwargs["parent_session_id"] for c in machine.attach.await_args_list] == [
        "parent-1",
        "parent-1-f2",
    ]
    machine.stored.assert_awaited_with("parent-1", "user-1")


@pytest.mark.asyncio
async def test_a_child_gets_its_own_grant_for_every_added_folder(machine):
    parent = _chat(_local(), folders=[_extra("f1"), _extra("f3", "d" * 64)])
    store = AsyncMock(side_effect=lambda _id, _user, change: change([]))
    machine.attach.side_effect = lambda *a, **kw: _binding(
        kw["session_id"],
        allowed_root=f"/granted/{kw['parent_session_id']}",
        root_grant=f"grant-{kw['session_id']}",
    )
    with patch(f"{_MOD}.update_session_local_folders", store):
        async with child_runtime("user-1", parent) as runtime:
            store.assert_not_awaited()

    child = runtime.session_id
    assert [
        (c.kwargs["session_id"], c.kwargs["parent_session_id"])
        for c in machine.attach.await_args_list
    ] == [
        (child, "parent-1"),
        (f"{child}-f1", "parent-1-f1"),
        (f"{child}-f3", "parent-1-f3"),
    ]
    assert [c.kwargs["parent_root_grant"] for c in machine.attach.await_args_list] == [
        "parent-grant",
        "parent-grant-f1",
        "parent-grant-f3",
    ]
    assert store.await_args is not None
    assert store.await_args.args[:2] == (child, "user-1")
    stored = store.await_args.args[2]([])
    assert [(f.folder_id, f.root_grant, f.allowed_root) for f in stored] == [
        ("f1", f"grant-{child}-f1", "/granted/parent-1-f1"),
        ("f3", f"grant-{child}-f3", "/granted/parent-1-f3"),
    ]
    assert sorted(c.args[1] for c in machine.detach.await_args_list) == sorted(
        [child, f"{child}-f1", f"{child}-f3"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "refused"),
    [
        ("ROOT_GRANT_INVALID", True),
        ("DIRECTORY_UNAVAILABLE", True),
        ("MACHINE_REQUEST_TIMEOUT", False),
    ],
)
async def test_an_added_folder_the_computer_cannot_give_is_left_out(
    machine, code, refused
):
    def attach(*_args, **kwargs):
        if kwargs["session_id"].endswith("-f1"):
            raise MachineControlError(code, "gone", refused=refused)
        return _binding(kwargs["session_id"])

    machine.attach.side_effect = attach
    store = AsyncMock(side_effect=lambda _id, _user, change: change([]))
    parent = _chat(_local(), folders=[_extra("f1"), _extra("f2", "d" * 64)])
    with patch(f"{_MOD}.update_session_local_folders", store):
        async with child_runtime("user-1", parent) as runtime:
            pass

    assert store.await_args is not None
    assert [f.folder_id for f in store.await_args.args[2]([])] == ["f2"]
    machine.delete.assert_not_awaited()
    # An attach that went unanswered may have happened, so it is undone too.
    detached = {c.args[1] for c in machine.detach.await_args_list}
    child = runtime.session_id
    assert detached == {child, f"{child}-f2"} | (set() if refused else {f"{child}-f1"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        MachineNotConnectedError("X", "off"),
        MachineControlError("SHIM_OVERLOADED", "busy", refused=True),
    ],
)
async def test_a_computer_that_fails_at_an_added_folder_opens_no_child(machine, error):
    def attach(*_args, **kwargs):
        if kwargs["session_id"].endswith("-f1"):
            raise error
        return _binding(kwargs["session_id"])

    machine.attach.side_effect = attach
    with pytest.raises(LocalRuntimeUnavailable):
        async with child_runtime("user-1", _chat(_local(), folders=[_extra()])):
            pytest.fail("a child must not be created")


@pytest.mark.asyncio
async def test_a_folder_removed_while_the_child_opens_is_not_given_to_it(machine):
    kept, removed = _extra("f1"), _extra("f2", "d" * 64)
    machine.stored.side_effect = [
        _chat(_local(), folders=[kept, removed]),
        _chat(_local(), folders=[kept]),
    ]
    store = AsyncMock(side_effect=lambda _id, _user, change: change([]))
    with patch(f"{_MOD}.update_session_local_folders", store):
        async with child_runtime("user-1", _chat(_local())):
            pass

    assert store.await_args is not None
    assert [f.folder_id for f in store.await_args.args[2]([])] == ["f1"]


@pytest.mark.asyncio
async def test_the_folders_a_child_lacks_are_named(machine):
    parent = _chat(_local(), folders=[_extra("f1"), _extra("f2", "d" * 64)])
    child = _chat(_local(), "child-1", folders=[_extra("f1")])
    machine.stored.side_effect = lambda session_id, _user: (
        child if session_id == "child-1" else None
    )
    note = await missing_folders_note("user-1", parent, "child-1")
    assert "/data/f2" in note
    assert "/data/f1" not in note


@pytest.mark.asyncio
async def test_nothing_is_said_when_no_folder_is_lacking(machine):
    parent = _chat(_local(), folders=[_extra("f1")])
    machine.stored.side_effect = lambda session_id, _user: (
        _chat(_local(), folders=[_extra("f1")]) if session_id == "child-1" else None
    )
    assert await missing_folders_note("user-1", parent, "child-1") == ""
    assert await missing_folders_note("user-1", parent, "gone") == ""
    cloud = _chat(CloudExecutionTargetMetadata())
    assert await missing_folders_note("user-1", cloud, "child-1") == ""
    machine.stored.side_effect = RuntimeError("database is down")
    assert await missing_folders_note("user-1", parent, "child-1") == ""


@pytest.mark.asyncio
async def test_a_child_whose_added_folders_cannot_be_saved_is_removed(machine):
    with patch(f"{_MOD}.update_session_local_folders", AsyncMock(return_value=None)):
        with pytest.raises(LocalRuntimeUnavailable):
            async with child_runtime("user-1", _chat(_local(), folders=[_extra()])):
                pass
    machine.delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("computers", "retry"), [("off", False), ("unknown", True)])
async def test_an_organization_that_keeps_computers_out_refuses(
    machine, computers, retry
):
    rule = OrganizationRule(organization="Acme", computers=computers)
    with patch(_ORG_RULE, AsyncMock(return_value=rule)):
        with pytest.raises(LocalRuntimeUnavailable) as raised:
            async with child_runtime("user-1", _chat(_local())):
                pytest.fail("a child must not be created")
    assert raised.value.retry is retry
    # The name is its admins' text, and this is what Otto reads.
    assert "Acme" not in str(raised.value)
    machine.attach.assert_not_awaited()
