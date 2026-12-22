"""A turn in a chat with several folders restores each one, and a folder the
computer cannot give back this turn does not take the others down."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import backend.copilot.sdk.service as service
from backend.copilot.local_folders import LocalFolder, local_folders
from backend.copilot.model import (
    ChatSession,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
)
from backend.copilot.sdk.service import (
    _detach_turn_local_executor_unshielded,
    _setup_local_pc_executor,
)
from backend.copilot.tools.local_pc_machine import MachineRootGrantRefusedError
from backend.copilot.tools.local_pc_shim import LocalPCShim

CHAT = "0b6f2d1e-3c4a-4d5e-8f90-1a2b3c4d5e6f"


def _target() -> LocalExecutionTargetMetadata:
    return LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="dir-1",
        allowed_root="/work/one",
        root_fingerprint="a" * 64,
        root_grant="grant-one",
    )


def _grants(*folder_ids: str) -> list[LocalFolderGrant]:
    return [
        LocalFolderGrant(
            folder_id=folder_id,
            directory_ref=f"dir-{folder_id}",
            allowed_root=f"/work/{folder_id}",
            root_fingerprint="b" * 64,
            root_grant=f"grant-{folder_id}",
        )
        for folder_id in folder_ids
    ]


def _session(*folder_ids: str) -> ChatSession:
    session = ChatSession.new(
        "user-1", dry_run=False, session_id=CHAT, execution_target=_target()
    )
    session.metadata.local_folders = _grants(*folder_ids)
    return session


def _shim(root: str) -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.machine_id = "machine-1"
    shim.allowed_root = root
    shim.platform = "linux"
    shim.arch = "x86_64"
    shim.files = MagicMock()
    shim.commands = MagicMock()
    shim._own_files = shim.files
    shim._own_commands = shim.commands
    shim.kill = AsyncMock()
    return shim


def _extras(session: ChatSession) -> list[LocalFolder]:
    return [f for f in local_folders(CHAT, session.metadata) if not f.is_primary]


@pytest.fixture
def restored():
    """The computer restores whatever it is asked to; records each session."""
    manager = MagicMock()
    manager.get_hello_async = AsyncMock(return_value=None)
    asked: list[str] = []

    async def _restore(_presence, binding):
        asked.append(binding.session_id)
        return binding

    shims = {
        CHAT: _shim("/work/one"),
        f"{CHAT}-f1": _shim("/work/f1"),
        f"{CHAT}-f2": _shim("/work/f2"),
    }

    async def _for_session(session_id, **_kwargs):
        shim = shims[session_id]
        if isinstance(shim, Exception):
            raise shim
        return shim

    with (
        patch("backend.copilot.sdk.service.get_shim_manager", return_value=manager),
        patch(
            "backend.copilot.sdk.service.is_feature_enabled",
            new_callable=AsyncMock,
            return_value=True,
        ),
        patch(
            "backend.copilot.sdk.service.get_machine_presence",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(
            "backend.copilot.sdk.service.restore_machine_session",
            new_callable=AsyncMock,
            side_effect=_restore,
        ),
        patch(
            "backend.copilot.sdk.service.detach_machine_session",
            new_callable=AsyncMock,
        ),
        patch.object(LocalPCShim, "for_session", side_effect=_for_session),
        patch(
            "backend.copilot.sdk.service.get_chat_session_metadata",
            new_callable=AsyncMock,
            return_value=_session("f1", "f2"),
        ),
    ):
        yield asked, shims


@pytest.mark.asyncio
async def test_each_folder_is_restored_under_its_own_grant(restored):
    asked, _shims = restored
    session = _session("f1", "f2")

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session)
    )

    assert shim is not None
    assert asked == [CHAT, f"{CHAT}-f1", f"{CHAT}-f2"]
    assert set(shim.folder_shims) == {"f1", "f2"}
    assert shim.shim_for_path("/work/f2/x") is shim.folder_shims["f2"]
    assert shim.shim_for_path("/work/one/x") is shim


@pytest.mark.asyncio
async def test_a_folder_the_computer_refuses_is_left_out_not_fatal(restored):
    _asked, _shims = restored
    session = _session("f1", "f2")
    real = service._setup_local_folder_executor

    async def _helper(session_id, user_id, chat_config, target):
        if session_id.endswith("-f1"):
            raise MachineRootGrantRefusedError("ROOT_GRANT_REFUSED", "changed")
        return await real(session_id, user_id, chat_config, target)

    with patch.object(service, "_setup_local_folder_executor", _helper):
        shim = await _setup_local_pc_executor(
            CHAT, "user-1", MagicMock(), _target(), _extras(session)
        )

    assert shim is not None
    assert set(shim.folder_shims) == {"f2"}
    assert len(shim.unavailable_folder_roots) == 1


@pytest.mark.asyncio
async def test_a_folder_that_never_connects_is_left_out(restored):
    _asked, shims = restored
    shims[f"{CHAT}-f1"] = ConnectionError("offline")  # type: ignore[assignment]
    session = _session("f1", "f2")

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session)
    )

    assert shim is not None
    assert set(shim.folder_shims) == {"f2"}
    assert len(shim.unavailable_folder_roots) == 1


@pytest.mark.asyncio
async def test_the_first_folder_failing_fails_the_turn(restored):
    _asked, shims = restored
    shims[CHAT] = ConnectionError("offline")  # type: ignore[assignment]
    session = _session("f1")

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session)
    )

    assert shim is None


@pytest.mark.asyncio
async def test_the_end_of_a_turn_detaches_the_first_folder_and_each_attached_one():
    session = _session("f1", "f2")
    shim = _shim("/work/one")
    shim.add_folder_shim("f1", _shim("/work/f1"))  # f2 never attached
    config = MagicMock(local_pc_executor_oauth_client_id="autogpt-local-executor")

    with (
        patch(
            "backend.copilot.sdk.service.get_machine_presence",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(
            "backend.copilot.sdk.service.detach_machine_session",
            new_callable=AsyncMock,
        ) as detach,
    ):
        await _detach_turn_local_executor_unshielded(shim, session, "user-1", config)

    assert [call.args[1] for call in detach.await_args_list] == [CHAT, f"{CHAT}-f1"]
    shim.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_setup_cancelled_midway_releases_what_it_had_connected(restored):
    """The caller has no shim yet, so the sessions already connected are
    released here, and the shim is stopped."""
    _asked, shims = restored
    session = _session("f1", "f2")
    real = service._setup_local_folder_executor

    async def _helper(session_id, user_id, chat_config, target):
        if session_id.endswith("-f2"):
            raise asyncio.CancelledError()
        return await real(session_id, user_id, chat_config, target)

    config = MagicMock(local_pc_executor_oauth_client_id="autogpt-local-executor")
    with (
        patch.object(service, "_setup_local_folder_executor", _helper),
        patch(
            "backend.copilot.sdk.service.detach_machine_session",
            new_callable=AsyncMock,
        ) as detach,
    ):
        with pytest.raises(asyncio.CancelledError):
            await _setup_local_pc_executor(
                CHAT, "user-1", config, _target(), _extras(session)
            )

    assert {call.args[1] for call in detach.await_args_list} == {
        CHAT,
        f"{CHAT}-f1",
        f"{CHAT}-f2",
    }
    shims[CHAT].kill.assert_awaited()


@pytest.mark.asyncio
async def test_a_continuation_takes_the_folders_stored_since_its_session_was_read():
    session = _session("f1")
    stored = MagicMock()
    stored.metadata.local_folders = _grants("f1", "f2")
    with patch.object(
        service,
        "get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=stored,
    ):
        await service._refresh_local_folders(session, "user-1")

    assert [grant.folder_id for grant in session.metadata.local_folders] == ["f1", "f2"]


@pytest.mark.asyncio
async def test_a_failed_folder_read_does_not_reuse_the_in_memory_list():
    session = _session("f1")
    with patch.object(
        service,
        "get_chat_session_metadata",
        new_callable=AsyncMock,
        side_effect=RuntimeError("db down"),
    ):
        with pytest.raises(RuntimeError, match="db down"):
            await service._refresh_local_folders(session, "user-1")


@pytest.mark.asyncio
async def test_a_follow_up_is_told_of_a_folder_added_since_the_first_message():
    from backend.copilot.local_executor import build_local_pc_env_context
    from backend.copilot.model import ChatMessage

    session = _session("f1")
    env = build_local_pc_env_context(
        platform="linux", arch="x86_64", allowed_root="/work/one"
    )
    session.messages = [
        ChatMessage(role="user", content=f"<env_context>\n{env}\n</env_context>\nhi")
    ]
    shim = _shim("/work/one")
    extra = _shim("/work/f1")
    shim.add_folder_shim("f1", extra)

    with patch.object(
        service, "record_folder_notice", new_callable=AsyncMock
    ) as record:
        query = await service._maybe_prepend_folder_update(
            session, True, shim, "next", "user-1"
        )

    assert query.startswith("<folder_update>")
    assert "additional_folder: /work/f1" in query
    assert query.endswith("next")
    record.assert_not_awaited()
    rebuilt = await service._maybe_prepend_folder_update(
        session, True, shim, "next", "user-1", force=True
    )
    assert rebuilt.startswith("<folder_update>")
    with patch.object(
        service, "record_folder_notice", new_callable=AsyncMock
    ) as record:
        await service._commit_folder_notice(session, shim, "user-1", query)
    record.assert_awaited_once()
    assert (
        await service._maybe_prepend_folder_update(session, False, shim, "next")
        == "next"
    )
    assert (
        await service._maybe_prepend_folder_update(session, True, None, "next")
        == "next"
    )


@pytest.mark.asyncio
async def test_a_windowed_chat_still_names_the_starting_folders():
    from backend.copilot.local_executor import build_local_pc_env_context
    from backend.copilot.model import ChatMessage

    session = _session("f1")
    env = build_local_pc_env_context(
        platform="linux", arch="x86_64", allowed_root="/work/one"
    )
    session.messages = [ChatMessage(role="user", content="later follow-up")]
    shim = _shim("/work/one")
    shim.add_folder_shim("f1", _shim("/work/f1"))
    first = ChatMessage(
        role="user", content=f"<env_context>\n{env}\n</env_context>\nhi"
    )

    with patch(
        "backend.copilot.sdk.service.chat_db",
        return_value=type(
            "DB",
            (),
            {
                "get_first_user_message_in_session": AsyncMock(return_value=first),
            },
        )(),
    ):
        query = await service._maybe_prepend_folder_update(
            session, True, shim, "next", "user-1", force=True
        )

    assert query.startswith("<folder_update>")
    assert "additional_folder: /work/f1" in query


@pytest.mark.asyncio
async def test_a_folder_being_removed_is_not_restored(restored):
    asked, _shims = restored
    session = _session("f1")
    session.metadata.local_folders[0] = session.metadata.local_folders[0].model_copy(
        update={"removing": True}
    )

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session)
    )

    assert shim is not None
    assert asked == [CHAT]
    assert shim.folder_shims == {}


@pytest.mark.asyncio
async def test_a_folder_marked_removing_after_restore_is_not_attached(restored):
    asked, _shims = restored
    session = _session("f1")
    stored = _session("f1")
    stored.metadata.local_folders[0] = stored.metadata.local_folders[0].model_copy(
        update={"removing": True}
    )

    with patch(
        "backend.copilot.sdk.service.get_chat_session_metadata",
        new_callable=AsyncMock,
        return_value=stored,
    ):
        shim = await _setup_local_pc_executor(
            CHAT, "user-1", MagicMock(), _target(), _extras(session)
        )

    assert shim is not None
    assert f"{CHAT}-f1" in asked
    assert shim.folder_shims == {}


@pytest.mark.asyncio
async def test_one_folder_failing_to_detach_does_not_leave_the_rest_attached():
    session = _session("f1")
    shim = _shim("/work/one")
    shim.add_folder_shim("f1", _shim("/work/f1"))
    config = MagicMock(local_pc_executor_oauth_client_id="autogpt-local-executor")

    async def _detach(_presence, session_id):
        if session_id == CHAT:
            raise RuntimeError("machine gone")

    with (
        patch(
            "backend.copilot.sdk.service.get_machine_presence",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(
            "backend.copilot.sdk.service.detach_machine_session",
            new_callable=AsyncMock,
            side_effect=_detach,
        ) as detach,
    ):
        await _detach_turn_local_executor_unshielded(shim, session, "user-1", config)

    assert [call.args[1] for call in detach.await_args_list] == [CHAT, f"{CHAT}-f1"]
    shim.kill.assert_awaited_once()
