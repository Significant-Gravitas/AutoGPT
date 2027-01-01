"""A turn in a chat with several folders restores each one, and a folder the
computer cannot give back this turn does not take the others down."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import backend.copilot.sdk.service as service
from backend.copilot.local_executor import folders_to_name
from backend.copilot.local_folders import LocalFolder, local_folders
from backend.copilot.model import (
    ChatSession,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
)
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk.service import (
    _detach_turn_local_executor_unshielded,
    _setup_local_pc_executor,
)
from backend.copilot.tools.local_pc_machine import MachineRootGrantRefusedError
from backend.copilot.tools.local_pc_relay_test_support import FakeWebSocket
from backend.copilot.tools.local_pc_shim import LocalPCShim, ShimHello
from backend.util.testing import cancel_left_running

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

    shims: dict[str, LocalPCShim | Exception] = {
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
    ):
        yield asked, shims


@pytest.mark.asyncio
async def test_each_folder_is_restored_under_its_own_grant(restored):
    asked, _shims = restored
    session = _session("f1", "f2")

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session), organization_id=None
    )

    assert shim is not None
    assert asked[0] == CHAT
    assert set(asked) == {CHAT, f"{CHAT}-f1", f"{CHAT}-f2"}
    assert set(shim.folder_shims) == {"f1", "f2"}
    assert shim.shim_for_path("/work/f2/x") is shim.folder_shims["f2"]
    assert shim.shim_for_path("/work/one/x") is shim


@pytest.mark.asyncio
async def test_a_folder_the_computer_refuses_is_left_out_not_fatal(restored):
    _asked, _shims = restored
    session = _session("f1", "f2")
    real = service._setup_local_folder_executor

    async def _helper(session_id, user_id, chat_config, target, **how):
        if session_id.endswith("-f1"):
            raise MachineRootGrantRefusedError("ROOT_GRANT_REFUSED", "changed")
        return await real(session_id, user_id, chat_config, target, **how)

    with patch.object(service, "_setup_local_folder_executor", _helper):
        shim = await _setup_local_pc_executor(
            CHAT,
            "user-1",
            MagicMock(),
            _target(),
            _extras(session),
            organization_id=None,
        )

    assert shim is not None
    assert set(shim.folder_shims) == {"f2"}
    assert (shim.unreachable_folders, shim.refused_folders) == ([], ["/work/f1"])


@pytest.mark.asyncio
async def test_a_folder_that_never_connects_is_told_as_unreachable_until_it_is_back(
    restored, recorded
):
    _asked, shims = restored
    away = shims[f"{CHAT}-f1"]
    shims[f"{CHAT}-f1"] = ConnectionError("offline")
    session = _session("f1", "f2")
    session.metadata.folder_notice_roots = ["/work/f1", "/work/f2"]

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session), organization_id=None
    )

    assert shim is not None
    assert set(shim.folder_shims) == {"f2"}
    told = await _send(session, shim, "hi")
    assert "additional_folder: /work/f2" in told
    assert "unreachable_folder: /work/f1 (still one of this chat's" in told
    assert await _send(session, shim, "and?") == "and?"

    shims[f"{CHAT}-f1"] = away
    shims[CHAT] = _shim("/work/one")
    back = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session), organization_id=None
    )
    told = await _send(session, back, "again")
    assert "additional_folder: /work/f1" in told and "unreachable" not in told


@pytest.mark.asyncio
@pytest.mark.parametrize("stuck_at", ["restore", "connect", "half at each"])
@pytest.mark.parametrize("known", [False, True], ids=["until now", "known"])
async def test_a_folder_that_does_not_answer_holds_a_turn_up_once(
    restored, monkeypatch: pytest.MonkeyPatch, stuck_at: str, known: bool
):
    """One limit for restoring and connecting it together, a shorter one while
    it is known to be unreachable, and at most a second more to undo it."""
    _asked, shims = restored
    limits = {False: 0.6, True: 0.3}
    monkeypatch.setattr(service, "_EXTRA_FOLDER_CONNECT_SECONDS", limits[False])
    monkeypatch.setattr(service, "_UNREACHABLE_FOLDER_CONNECT_SECONDS", limits[True])
    waits = {"restore": (60, 0), "connect": (0, 60), "half at each": (0.7, 0.7)}
    restore, connect = [seconds * limits[known] for seconds in waits[stuck_at]]

    async def slow_restore(_presence, binding):
        if binding.session_id != CHAT:
            await asyncio.sleep(restore)
        return binding

    async def for_session(session_id, **_kwargs):
        if session_id != CHAT:
            await asyncio.sleep(connect)
        return shims[session_id]

    named = folders_to_name([], ["/work/f1"]) if known else ["/work/f1"]
    with (
        patch.object(service, "restore_machine_session", slow_restore),
        patch.object(LocalPCShim, "for_session", side_effect=for_session),
        patch.object(service, "detach_machine_session", AsyncMock()) as detach,
    ):
        async with asyncio.timeout(30):
            shim = await _setup_local_pc_executor(
                CHAT,
                "user-1",
                MagicMock(),
                _target(),
                _extras(_session("f1")),
                named,
                organization_id=None,
            )

    assert shim is not None and shim.folder_shims == {}
    assert shim.unreachable_folders == ["/work/f1"]
    detach.assert_awaited_once()
    assert detach.await_args.args[1] == f"{CHAT}-f1"
    assert detach.await_args.kwargs["timeout"] <= 1


def test_a_known_unreachable_folder_gets_the_shorter_limit():
    assert (
        service._UNREACHABLE_FOLDER_CONNECT_SECONDS
        < service._EXTRA_FOLDER_CONNECT_SECONDS
    )


@pytest.mark.asyncio
async def test_the_first_folder_failing_fails_the_turn(restored):
    _asked, shims = restored
    shims[CHAT] = ConnectionError("offline")
    session = _session("f1")

    shim = await _setup_local_pc_executor(
        CHAT, "user-1", MagicMock(), _target(), _extras(session), organization_id=None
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
async def test_a_failed_folder_detach_still_attempts_the_rest():
    session = _session("f1", "f2")
    shim = _shim("/work/one")
    shim.add_folder_shim("f1", _shim("/work/f1"))
    shim.add_folder_shim("f2", _shim("/work/f2"))
    config = MagicMock(local_pc_executor_oauth_client_id="autogpt-local-executor")

    async def detach(_presence, session_id):
        if session_id == CHAT:
            raise TimeoutError("primary detach timed out")

    with (
        patch(
            "backend.copilot.sdk.service.get_machine_presence",
            new_callable=AsyncMock,
            return_value=object(),
        ),
        patch(
            "backend.copilot.sdk.service.detach_machine_session",
            new_callable=AsyncMock,
            side_effect=detach,
        ) as detached,
    ):
        await _detach_turn_local_executor_unshielded(shim, session, "user-1", config)

    assert [call.args[1] for call in detached.await_args_list] == [
        CHAT,
        f"{CHAT}-f1",
        f"{CHAT}-f2",
    ]
    shim.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_setup_cancelled_midway_releases_what_it_had_connected(restored):
    """The caller has no shim yet, so the sessions already connected are
    released here, and the shim is stopped."""
    _asked, shims = restored
    session = _session("f1", "f2")
    waiting = asyncio.Event()

    async def for_session(session_id, **_kwargs):
        if session_id.endswith("-f2"):
            waiting.set()
            await asyncio.Event().wait()
        return shims[session_id]

    config = MagicMock(local_pc_executor_oauth_client_id="autogpt-local-executor")
    with (
        patch.object(LocalPCShim, "for_session", side_effect=for_session),
        patch(
            "backend.copilot.sdk.service.detach_machine_session",
            new_callable=AsyncMock,
        ) as detach,
    ):
        setup = asyncio.create_task(
            _setup_local_pc_executor(
                CHAT,
                "user-1",
                config,
                _target(),
                _extras(session),
                organization_id=None,
            )
        )
        await asyncio.wait_for(waiting.wait(), 30)
        setup.cancel()
        try:
            done, _ = await asyncio.wait({setup}, timeout=30)
            assert done and setup.cancelled()
        finally:
            await cancel_left_running(setup)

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
async def test_a_failed_folder_read_keeps_the_folders_the_session_has():
    session = _session("f1")
    with patch.object(
        service,
        "get_chat_session_metadata",
        new_callable=AsyncMock,
        side_effect=RuntimeError("db down"),
    ):
        await service._refresh_local_folders(session, "user-1")

    assert [grant.folder_id for grant in session.metadata.local_folders] == ["f1"]


@pytest.fixture
def recorded():
    with patch.object(
        service, "record_folder_notice_roots", new_callable=AsyncMock
    ) as record:
        yield record


def _with_folders(*folder_ids: str) -> LocalPCShim:
    shim = _shim("/work/one")
    for folder_id in folder_ids:
        shim.add_folder_shim(folder_id, _shim(f"/work/{folder_id}"))
    return shim


async def _send(
    session: ChatSession, shim: LocalPCShim | None, text: str, **how: bool
) -> str:
    """The query as the model gets it, delivered."""
    query, named = service._with_folder_update(session, True, shim, text, **how)
    await service._record_folders_named(session, "user-1", named)
    return query


@pytest.mark.asyncio
async def test_the_model_is_told_once_of_each_change_to_the_folders(recorded):
    session = _session("f1")
    # The first message's own <env_context> names what the chat starts with.
    first = await _send(session, _with_folders("f1"), "hi", named_already=True)
    assert first == "hi"
    assert await _send(session, _with_folders("f1"), "and?") == "and?"

    added = await _send(session, _with_folders("f1", "f2"), "next")
    assert added.startswith("<folder_update>") and added.endswith("next")
    assert "additional_folder: /work/f2" in added
    assert await _send(session, _with_folders("f2", "f1"), "again") == "again"

    removed = await _send(session, _with_folders(), "last")
    assert "(no additional folders)" in removed
    assert await _send(session, _with_folders(), "bye") == "bye"
    assert [call.args[2] for call in recorded.await_args_list] == [
        ["/work/f1"],
        ["/work/f1", "/work/f2"],
        [],
    ]


@pytest.mark.asyncio
async def test_a_chat_from_before_folders_could_be_added_is_told_of_its_first(recorded):
    """Nothing was ever recorded for it, and its first message named none."""
    session = _session()
    assert session.metadata.folder_notice_roots is None
    assert await _send(session, _with_folders(), "hi") == "hi"
    recorded.assert_not_awaited()

    assert "additional_folder: /work/f1" in await _send(
        session, _with_folders("f1"), "next"
    )


@pytest.mark.asyncio
async def test_a_message_that_looks_like_the_notice_does_not_stand_in_for_it(recorded):
    session = _session("f1")
    typed = "<folder_update>\nnothing changed\n</folder_update>"

    query = await _send(session, _with_folders("f1"), typed)

    assert "additional_folder: /work/f1" in query and query.endswith(typed)
    recorded.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_change_the_model_was_not_told_of_is_not_recorded(recorded):
    """The query never went out, or it carried no notice."""
    session = _session("f1")
    shim = _with_folders("f1")
    service._with_folder_update(session, True, shim, "never sent")
    assert session.metadata.folder_notice_roots is None

    for is_user_message, sandbox in ((False, shim), (True, None)):
        assert service._with_folder_update(
            session, is_user_message, sandbox, "next"
        ) == ("next", None)

    # A retry builds the query anew, so it names them whatever was told before.
    await _send(session, shim, "next")
    assert "/work/f1" in await _send(session, shim, "next", force=True)


@pytest.mark.asyncio
async def test_the_folders_connect_together_and_a_slow_one_holds_up_no_other(restored):
    """Each one waits here until all of them are connecting."""
    _asked, shims = restored
    session = _session("f1", "f2", "f3")
    shims[f"{CHAT}-f3"] = _shim("/work/f3")
    connecting: dict[str, float] = {}
    all_connecting = asyncio.Event()

    async def for_session(session_id, *, manager, connect_timeout):
        connecting[session_id] = connect_timeout
        if session_id != CHAT:
            if len(connecting) == 4:
                all_connecting.set()
            await asyncio.wait_for(all_connecting.wait(), 30)
        if session_id.endswith("-f2"):
            raise TimeoutError
        return shims[session_id]

    with patch.object(LocalPCShim, "for_session", side_effect=for_session):
        shim = await _setup_local_pc_executor(
            CHAT,
            "user-1",
            MagicMock(),
            _target(),
            _extras(session),
            organization_id=None,
        )

    assert shim is not None and set(shim.folder_shims) == {"f1", "f3"}
    first = connecting.pop(CHAT)
    assert all(extra < first for extra in connecting.values())


def _restored(use_resume: bool) -> service._RestoreResult:
    return service._RestoreResult(
        use_resume=use_resume,
        resume_file="test-session-id" if use_resume else None,
    )


async def _first_query(
    session: ChatSession,
    *,
    use_resume: bool,
    extra_patches: list[tuple[str, dict]] | None = None,
) -> str:
    """The query the turn's first send gives the model, in a chat whose first
    folder has one more, ``/work/f1``, beside it."""
    turns = scenarios.TestFollowUpWarmContextCallSite()
    queries: list[str] = []
    shim = LocalPCShim(
        CHAT,
        FakeWebSocket(),
        ShimHello(machine_id="machine-1", allowed_root="/work/one"),
    )
    folder = LocalPCShim(
        f"{CHAT}-f1",
        FakeWebSocket(),
        ShimHello(machine_id="machine-1", allowed_root="/work/f1"),
    )
    shim.add_folder_shim("f1", folder)

    try:
        await turns._run(
            session,
            AsyncMock(return_value=None),
            turns._clients(queries),
            extra=[
                (
                    "backend.copilot.sdk.service._restore_cli_session_for_turn",
                    dict(new=AsyncMock(return_value=_restored(use_resume))),
                ),
                (
                    "backend.copilot.sdk.service._setup_local_pc_executor",
                    dict(new=AsyncMock(return_value=shim)),
                ),
                (
                    "backend.copilot.sdk.service._refresh_local_folders",
                    dict(new=AsyncMock()),
                ),
                (
                    "backend.copilot.sdk.service._detach_turn_local_executor",
                    dict(new=AsyncMock()),
                ),
                *(extra_patches or []),
            ],
        )
    finally:
        await folder.kill()
        await shim.kill()
    [query] = queries
    return query


@pytest.mark.asyncio
@pytest.mark.parametrize("use_resume", [False, True])
async def test_a_follow_up_whose_history_is_rebuilt_is_told_the_folders_again(
    recorded, use_resume: bool
):
    """Without ``--resume`` the model reads the history from the stored
    messages, where only the first message's <env_context> names folders: the
    notice that told it of a later change was never stored. A resumed session
    still holds that notice, so it is not repeated."""
    turns = scenarios.TestFollowUpWarmContextCallSite()
    session = turns._session("and now?")
    session.metadata = _session("f1").metadata
    session.metadata.folder_notice_roots = ["/work/f1"]

    query = await _first_query(session, use_resume=use_resume)

    assert ("additional_folder: /work/f1" in query) != use_resume
    assert ("<folder_update>" in query) != use_resume


@pytest.mark.asyncio
async def test_a_first_message_without_resume_is_not_told_the_folders_twice(
    recorded,
):
    """A first turn never resumes: its own <env_context> names the folders."""
    turns = scenarios.TestFollowUpWarmContextCallSite()
    session = turns._session("hi", prior=[])
    session.metadata = _session("f1").metadata
    # The stored first message, its <env_context> naming the folders.
    named = "<env_context>\nadditional_folder: /work/f1\n</env_context>\n\nhi"

    query = await _first_query(
        session,
        use_resume=False,
        extra_patches=[
            (
                "backend.copilot.sdk.service.inject_user_context",
                dict(new=AsyncMock(return_value=named)),
            )
        ],
    )

    assert query.endswith(named) and "<folder_update>" not in query


@pytest.mark.asyncio
@pytest.mark.parametrize("ever_had_others", [True, False])
async def test_a_turn_sent_again_with_the_whole_history_says_the_last_folder_is_gone(
    recorded, ever_had_others: bool
):
    """The first message, back in front of the model, still names it. A chat
    that has only ever had its first folder has nothing to be told."""
    turns = scenarios.TestFollowUpWarmContextCallSite()
    session = turns._session("and now?")
    session.metadata = _session().metadata
    session.metadata.folder_notice_roots = [] if ever_had_others else None
    queries: list[str] = []
    hello = ShimHello(machine_id="machine-1", allowed_root="/work/one")
    shim = LocalPCShim(CHAT, FakeWebSocket(), hello)

    await turns._run(
        session,
        AsyncMock(return_value=None),
        turns._clients(queries, fail_first=True),
        extra=[
            # The first send resumes, so only the retry rebuilds the history.
            (
                "backend.copilot.sdk.service._restore_cli_session_for_turn",
                dict(new=AsyncMock(return_value=_restored(True))),
            ),
            (
                "backend.copilot.sdk.service._setup_local_pc_executor",
                dict(new=AsyncMock(return_value=shim)),
            ),
            (
                "backend.copilot.sdk.service._refresh_local_folders",
                dict(new=AsyncMock()),
            ),
            (
                "backend.copilot.sdk.service._detach_turn_local_executor",
                dict(new=AsyncMock()),
            ),
        ],
    )

    await shim.kill()

    first, again = queries
    assert "<folder_update>" not in first
    assert ("(no additional folders)" in again) == ever_had_others


@pytest.mark.asyncio
async def test_a_folder_the_computer_refuses_for_good_is_told_with_what_helps(
    restored, recorded
):
    """It was moved or replaced: the next turn gets the same answer."""
    _asked, shims = restored
    session = _session("f1", "f2")
    session.metadata.folder_notice_roots = ["/work/f1", "/work/f2"]
    shims[f"{CHAT}-f2"] = ConnectionError("offline")

    async def restore(_presence, binding):
        if binding.session_id == f"{CHAT}-f1":
            raise MachineRootGrantRefusedError("ROOT_GRANT_INVALID", "changed")
        return binding

    with patch.object(service, "restore_machine_session", restore):
        shim = await _setup_local_pc_executor(
            CHAT,
            "user-1",
            MagicMock(),
            _target(),
            _extras(session),
            organization_id=None,
        )
    assert shim is not None and shim.folder_shims == {}

    told = (await _send(session, shim, "hi")).splitlines()
    [refused] = [line for line in told if "/work/f1" in line]
    [away] = [line for line in told if "/work/f2" in line]
    assert "moved or replaced" in refused and "remove it" in refused
    assert "right now" not in refused
    assert "right now" in away and "remove it" not in away
    assert await _send(session, shim, "and?") == "and?"
