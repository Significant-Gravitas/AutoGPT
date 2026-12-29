"""Several folders in one Local PC conversation: start with them, add one,
remove one, and keep each user's and each folder's grant apart."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock
from fastapi import HTTPException

from backend.api.features.chat import routes as chat_routes
from backend.copilot.local_folders import (
    folder_session_id,
    looks_like_folder_session_id,
    split_folder_session_id,
)
from backend.copilot.model import (
    MAX_LOCAL_FOLDERS,
    ChatSession,
    LocalFolderGrant,
    PublicChatSessionMetadata,
)
from backend.copilot.tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
)
from backend.copilot.tools.local_pc_shim import ShimHello
from backend.util.exceptions import NotFoundError

ROOTS = {
    "dir-1": "/work/one",
    "dir-2": "/work/two",
    "dir-3": "/work/three",
    "dir-4": "/work/four",
    "dir-5": "/work/five",
    "dir-dup": "/work/one",
}
CTX = SimpleNamespace(org_id="org-1", team_id=None)
_REAL_WRITABLE = chat_routes.get_writable_chat


class _World:
    """An in-memory computer and chat table the routes run against."""

    def __init__(self, mocker: pytest_mock.MockerFixture) -> None:
        self.rows: dict[str, ChatSession] = {}
        self.attached: dict[str, MachineSessionBinding] = {}
        self.detached: list[str] = []
        self.held_at_detach: dict[str, list[str]] = {}
        self.closed: list[str] = []
        self.presence = SimpleNamespace(connection_id="connection-1")

        async def _attach(_presence, *, session_id, browse_id, directory_ref):
            if session_id in self.attached:
                raise MachineControlError(
                    "SESSION_ALREADY_ACTIVE", "already attached", refused=True
                )
            if directory_ref not in ROOTS:
                raise MachineControlError(
                    "DIRECTORY_REFERENCE_INVALID", "unknown", refused=True
                )
            binding = MachineSessionBinding(
                session_id=session_id,
                allowed_root=ROOTS[directory_ref],
                fingerprint="a" * 64,
                revision=1,
                # A grant names its own session.
                root_grant=f"grant-for-{session_id}",
            )
            self.attached[session_id] = binding
            return binding

        async def _detach(_presence, session_id):
            self.attached.pop(session_id, None)
            self.detached.append(session_id)
            # What the chat still holds when the computer lets go of a folder.
            chat_id, folder = split_folder_session_id(session_id)
            row = self.rows.get(chat_id)
            if row is not None:
                self.held_at_detach[session_id] = [
                    f.folder_id for f in row.metadata.local_folders
                ]

        async def _activate(_presence, binding):
            return binding

        async def _create(user_id, *, session_id, execution_target, **kwargs):
            row = ChatSession.new(
                user_id,
                dry_run=False,
                session_id=session_id,
                execution_target=execution_target,
                organization_id=kwargs.get("organization_id"),
                team_id=kwargs.get("team_id"),
            )
            self.rows[session_id] = row
            return row

        async def _owned(session_id, user_id, ctx=None):
            row = self.rows.get(session_id)
            if row is None or row.user_id != user_id:
                raise HTTPException(status_code=404, detail="Session not found")
            return row

        async def _update_folders(session_id, user_id, change):
            row = self.rows.get(session_id)
            if row is None or row.user_id != user_id:
                return None
            before = list(row.metadata.local_folders)
            row.metadata.local_folders = change(before)
            row.metadata.last_folder_number = max(
                [
                    row.metadata.last_folder_number,
                    *(int(f.folder_id[1:]) for f in before),
                    *(int(f.folder_id[1:]) for f in row.metadata.local_folders),
                ]
            )
            return row.metadata.local_folders

        async def _reserve(session_id, user_id, pick):
            row = self.rows.get(session_id)
            if row is None or row.user_id != user_id:
                return None
            folder_id = pick(row.metadata)
            row.metadata.last_folder_number = int(folder_id[1:])
            return folder_id

        manager = MagicMock()
        manager.wait_for = AsyncMock()
        manager.get_hello_async = AsyncMock(
            side_effect=lambda session_id: ShimHello(
                machine_id="machine-1",
                platform="linux",
                arch="x86_64",
                allowed_root=self.attached[session_id].allowed_root,
            )
        )
        manager.close_existing_session = AsyncMock(
            side_effect=lambda session_id: self.closed.append(session_id)
        )

        base = "backend.api.features.chat.routes."
        self.delete = AsyncMock(return_value=True)
        for name, value in {
            "is_local_executor_enabled": AsyncMock(return_value=True),
            "get_machine_presence": AsyncMock(return_value=self.presence),
            "attach_machine_session": AsyncMock(side_effect=_attach),
            "detach_machine_session": AsyncMock(side_effect=_detach),
            "activate_machine_session": AsyncMock(side_effect=_activate),
            "create_chat_session": AsyncMock(side_effect=_create),
            "reserve_session_folder_id": AsyncMock(side_effect=_reserve),
            "update_session_local_folders": AsyncMock(side_effect=_update_folders),
            "delete_chat_session": self.delete,
            "get_shim_manager": MagicMock(return_value=manager),
            "get_writable_chat": AsyncMock(side_effect=_owned),
        }.items():
            mocker.patch(base + name, value)
        mocker.patch(
            base + "ChatConfig",
            return_value=SimpleNamespace(
                local_pc_executor_oauth_client_id="autogpt-local-executor"
            ),
        )

    @staticmethod
    def target(*extra: str, first: str = "dir-1"):
        return chat_routes.LocalExecutionTargetRequest(
            machine_id="machine-1",
            expected_connection_id="connection-1",
            browse_id="browse-1",
            directory_ref=first,
            extra_directories=[
                chat_routes.ExtraDirectoryRequest(
                    browse_id=f"browse-{n}", directory_ref=ref
                )
                for n, ref in enumerate(extra, start=2)
            ],
        )

    async def create(self, *extra: str, user_id: str = "user-1"):
        return await chat_routes._create_local_chat_session(
            user_id=user_id,
            organization_id=None,
            team_id=None,
            dry_run=False,
            target=self.target(*extra),
        )

    @staticmethod
    def add_request(directory_ref: str):
        return chat_routes.AddLocalFolderRequest(
            expected_connection_id="connection-1",
            browse_id="browse-1",
            directory_ref=directory_ref,
        )


@pytest.fixture
def world(mocker: pytest_mock.MockerFixture) -> _World:
    return _World(mocker)


def _roots(response) -> list[str]:
    return [folder.allowed_root for folder in response.folders]


@pytest.mark.asyncio
async def test_start_with_several_folders_gives_each_its_own_grant(world: _World):
    session = await world.create("dir-2", "dir-3")

    folders = session.metadata.local_folders
    assert [f.folder_id for f in folders] == ["f1", "f2"]
    assert [f.allowed_root for f in folders] == ["/work/two", "/work/three"]
    # Each grant is the one the computer signed for its own session.
    assert session.metadata.execution_target.root_grant == (
        f"grant-for-{session.session_id}"
    )
    assert [f.root_grant for f in folders] == [
        f"grant-for-{folder_session_id(session.session_id, 'f1')}",
        f"grant-for-{folder_session_id(session.session_id, 'f2')}",
    ]
    # The first folder stays the chat's working directory.
    assert session.metadata.execution_target.allowed_root == "/work/one"
    # Nothing stays attached after the create: a turn restores them.
    assert world.attached == {}


@pytest.mark.asyncio
async def test_single_folder_chat_is_unchanged_and_reads_as_a_list_of_one(
    world: _World,
):
    session = await world.create()

    assert session.metadata.local_folders == []
    public = PublicChatSessionMetadata.from_internal(session.metadata, for_creator=True)
    assert public.execution_target.kind == "local"
    assert [f.folder_id for f in public.execution_target.folders] == ["f0"]
    assert public.execution_target.allowed_root == "/work/one"


@pytest.mark.asyncio
async def test_public_view_never_carries_a_grant(world: _World):
    session = await world.create("dir-2")

    public = PublicChatSessionMetadata.from_internal(session.metadata, for_creator=True)

    assert "grant" not in public.model_dump_json()
    assert [f.allowed_root for f in public.execution_target.folders] == [
        "/work/one",
        "/work/two",
    ]


@pytest.mark.asyncio
async def test_the_same_folder_twice_at_start_is_refused_and_undone(world: _World):
    with pytest.raises(HTTPException) as refused:
        await world.create("dir-dup")

    assert refused.value.status_code == 409
    assert refused.value.detail == {
        "message": "That folder is already part of this chat",
        "refused_directory_ref": "dir-dup",
    }
    assert world.attached == {}
    assert world.rows == {}


@pytest.mark.asyncio
async def test_a_refused_start_undoes_only_what_it_attached(world: _World):
    """The computer refused the third folder, so no session of it was made."""
    with pytest.raises(HTTPException):
        await world.create("dir-2", "missing")

    chat_id, *extras = [split_folder_session_id(s) for s in world.detached]
    assert chat_id[1] == "f0"
    assert [folder for _, folder in extras] == ["f1"]


@pytest.mark.asyncio
async def test_a_refused_first_folder_is_named_and_nothing_is_undone(world: _World):
    with pytest.raises(HTTPException) as refused:
        await chat_routes._create_local_chat_session(
            user_id="user-1",
            organization_id=None,
            team_id=None,
            dry_run=False,
            target=world.target("dir-2", first="missing"),
        )

    assert refused.value.status_code == 409
    assert refused.value.detail == {
        "message": "unknown",
        "refused_directory_ref": "missing",
    }
    assert (world.detached, world.rows) == ([], {})


@pytest.mark.asyncio
async def test_a_failed_extra_folder_undoes_every_attach(world: _World):
    with pytest.raises(HTTPException) as refused:
        await world.create("dir-2", "missing")

    assert refused.value.status_code == 409
    # The page names the folder and keeps the person's picks.
    assert refused.value.detail == {
        "message": "unknown",
        "refused_directory_ref": "missing",
    }
    assert world.attached == {}
    assert world.rows == {}


def test_too_many_folders_at_start_is_refused_by_the_request_model():
    with pytest.raises(ValueError):
        chat_routes.LocalExecutionTargetRequest(
            machine_id="machine-1",
            expected_connection_id="connection-1",
            browse_id="browse-1",
            directory_ref="dir-1",
            extra_directories=[
                chat_routes.ExtraDirectoryRequest(browse_id="b", directory_ref="a")
            ]
            * MAX_LOCAL_FOLDERS,
        )


@pytest.mark.asyncio
async def test_add_a_folder_in_the_middle_of_a_conversation(world: _World):
    session = await world.create()

    response = await chat_routes.add_local_folder(
        session.session_id, world.add_request("dir-2"), "user-1", CTX
    )

    assert _roots(response) == ["/work/one", "/work/two"]
    stored = world.rows[session.session_id].metadata.local_folders
    assert [f.folder_id for f in stored] == ["f1"]
    assert stored[0].root_grant == (
        f"grant-for-{folder_session_id(session.session_id, 'f1')}"
    )
    assert world.attached == {}
    extra = folder_session_id(session.session_id, "f1")
    assert extra in world.detached
    assert world.held_at_detach[extra] == []


@pytest.mark.asyncio
async def test_a_refused_attach_does_not_detach_a_session_it_never_made(
    world: _World,
):
    session = await world.create()
    live = folder_session_id(session.session_id, "f1")
    world.attached[live] = MachineSessionBinding(
        session_id=live,
        allowed_root="/work/other",
        fingerprint="b" * 64,
        revision=1,
        root_grant="live-grant",
    )

    detached_before = list(world.detached)

    with pytest.raises(HTTPException) as refused:
        await chat_routes.add_local_folder(
            session.session_id, world.add_request("dir-2"), "user-1", CTX
        )

    assert refused.value.status_code == 409
    assert world.detached == detached_before
    assert live in world.attached


@pytest.mark.asyncio
async def test_an_error_after_the_folder_is_saved_leaves_it_open_for_a_message(
    world: _World, mocker: pytest_mock.MockerFixture
):
    """The folder is saved, and a message already works in it, when the add
    itself fails. Undoing the add would end the folder under the message."""
    session = await world.create()
    extra = folder_session_id(session.session_id, "f1")
    save = chat_routes.update_session_local_folders

    async def saved_then_lost(session_id, user_id, change):
        await save(session_id, user_id, change)
        world.attached[extra] = MachineSessionBinding(
            session_id=extra,
            allowed_root="/work/two",
            fingerprint="a" * 64,
            revision=1,
            root_grant="in-use",
        )
        raise ConnectionError("the answer was lost")

    mocker.patch.object(chat_routes, "update_session_local_folders", saved_then_lost)

    with pytest.raises(ConnectionError):
        await chat_routes.add_local_folder(
            session.session_id, world.add_request("dir-2"), "user-1", CTX
        )

    assert list(world.attached) == [extra]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gone, told",
    [
        (MachineNotConnectedError, "Your computer isn't connected."),
        (MachineConnectionStaleError, "Your computer reconnected."),
    ],
)
async def test_an_add_says_in_plain_words_that_the_computer_is_away(
    world: _World, mocker: pytest_mock.MockerFixture, gone, told: str
):
    session = await world.create()
    mocker.patch.object(
        chat_routes,
        "get_machine_presence",
        AsyncMock(side_effect=gone("CODE", "The Local PC executor is not there")),
    )

    with pytest.raises(HTTPException) as refused:
        await chat_routes.add_local_folder(
            session.session_id, world.add_request("dir-2"), "user-1", CTX
        )

    assert refused.value.status_code == 409
    assert refused.value.detail.startswith(told)
    assert world.rows[session.session_id].metadata.local_folders == []


@pytest.mark.asyncio
async def test_a_folder_already_in_the_conversation_is_refused(world: _World):
    session = await world.create("dir-2")

    for duplicate in ("dir-dup", "dir-2"):
        with pytest.raises(HTTPException) as refused:
            await chat_routes.add_local_folder(
                session.session_id, world.add_request(duplicate), "user-1", CTX
            )
        assert refused.value.status_code == 409

    assert len(world.rows[session.session_id].metadata.local_folders) == 1
    assert world.attached == {}


@pytest.mark.asyncio
async def test_a_conversation_holds_at_most_the_cap(world: _World):
    session = await world.create("dir-2", "dir-3", "dir-4")

    with pytest.raises(HTTPException) as refused:
        await chat_routes.add_local_folder(
            session.session_id, world.add_request("dir-5"), "user-1", CTX
        )

    assert refused.value.status_code == 409
    assert len(world.rows[session.session_id].metadata.local_folders) == 3


@pytest.mark.asyncio
async def test_remove_a_folder_detaches_it_and_leaves_the_others(world: _World):
    session = await world.create("dir-2", "dir-3")

    response = await chat_routes.remove_local_folder(
        session.session_id, "f1", "user-1", CTX
    )

    assert _roots(response) == ["/work/one", "/work/three"]
    stored = world.rows[session.session_id].metadata.local_folders
    assert [f.folder_id for f in stored] == ["f2"]
    removed = folder_session_id(session.session_id, "f1")
    assert removed in world.detached
    assert world.closed == [removed]


@pytest.mark.asyncio
async def test_a_removed_folders_grant_is_gone_before_the_computer_lets_go(
    world: _World,
):
    session = await world.create("dir-2", "dir-3")
    removed = folder_session_id(session.session_id, "f1")

    await chat_routes.remove_local_folder(session.session_id, "f1", "user-1", CTX)

    assert "f1" not in world.held_at_detach[removed]
    assert world.closed == [removed]


@pytest.mark.asyncio
async def test_a_removed_folders_id_is_not_reused_by_the_next_add(world: _World):
    session = await world.create("dir-2")

    await chat_routes.remove_local_folder(session.session_id, "f1", "user-1", CTX)
    added = await chat_routes.add_local_folder(
        session.session_id,
        world.add_request("dir-3"),
        "user-1",
        CTX,
    )

    stored = world.rows[session.session_id].metadata.local_folders
    assert [f.folder_id for f in stored] == ["f2"]
    assert _roots(added)[-1] == "/work/three"


@pytest.mark.asyncio
async def test_the_first_folder_cannot_be_removed(world: _World):
    session = await world.create("dir-2")

    with pytest.raises(HTTPException) as refused:
        await chat_routes.remove_local_folder(session.session_id, "f0", "user-1", CTX)

    assert refused.value.status_code == 409
    assert len(world.rows[session.session_id].metadata.local_folders) == 1


@pytest.mark.asyncio
async def test_a_delayed_delete_does_not_remove_a_replacement_folder(world: _World):
    session = await world.create("dir-2")
    row = world.rows[session.session_id]
    stale = row.model_copy(deep=True)
    # The folder was replaced after this request's session read.
    row.metadata.local_folders = [
        row.metadata.local_folders[0].model_copy(
            update={
                "allowed_root": "/work/three",
                "root_grant": "grant-for-replacement",
            }
        )
    ]

    async def owned(session_id, user_id, ctx=None):
        return stale

    previous = chat_routes.get_writable_chat
    chat_routes.get_writable_chat = owned
    detached_before = list(world.detached)
    try:
        with pytest.raises(HTTPException) as refused:
            await chat_routes.remove_local_folder(
                session.session_id, "f1", "user-1", CTX
            )
    finally:
        chat_routes.get_writable_chat = previous

    assert refused.value.status_code == 404
    stored = row.metadata.local_folders
    assert stored[0].allowed_root == "/work/three"
    assert world.detached == detached_before


@pytest.mark.asyncio
async def test_removing_a_folder_that_is_not_there_is_a_404(world: _World):
    session = await world.create()

    with pytest.raises(HTTPException) as refused:
        await chat_routes.remove_local_folder(session.session_id, "f3", "user-1", CTX)

    assert refused.value.status_code == 404


@pytest.mark.asyncio
async def test_another_user_cannot_add_or_remove_a_folder(world: _World):
    session = await world.create("dir-2")

    with pytest.raises(HTTPException) as refused:
        await chat_routes.add_local_folder(
            session.session_id, world.add_request("dir-3"), "user-2", CTX
        )
    assert refused.value.status_code == 404
    with pytest.raises(HTTPException) as refused:
        await chat_routes.remove_local_folder(session.session_id, "f1", "user-2", CTX)
    assert refused.value.status_code == 404

    assert len(world.rows[session.session_id].metadata.local_folders) == 1
    assert world.attached == {}


@pytest.mark.asyncio
async def test_losing_workspace_access_cannot_add_or_remove_a_folder(
    world: _World, mocker: pytest_mock.MockerFixture
):
    session = await world.create("dir-2")
    row = world.rows[session.session_id]
    row.organization_id = "org-1"
    row.team_id = "team-1"
    mocker.patch.object(chat_routes, "get_writable_chat", _REAL_WRITABLE)
    mocker.patch(
        "backend.copilot.chats.sessions.get_chat_session_metadata",
        AsyncMock(return_value=row),
    )
    mocker.patch(
        "backend.copilot.chats.sessions.has_live_resource_access",
        AsyncMock(return_value=False),
    )
    ctx = SimpleNamespace(org_id="org-1", team_id="team-1")

    with pytest.raises(NotFoundError):
        await chat_routes.add_local_folder(
            session.session_id, world.add_request("dir-3"), "user-1", ctx
        )
    with pytest.raises(NotFoundError):
        await chat_routes.remove_local_folder(session.session_id, "f1", "user-1", ctx)
    assert [f.folder_id for f in row.metadata.local_folders] == ["f1"]
    assert world.attached == {}


def test_folder_session_ids_round_trip_and_a_plain_chat_id_is_the_first_folder():
    chat_id = "0b6f2d1e-3c4a-4d5e-8f90-1a2b3c4d5e6f"

    assert folder_session_id(chat_id, "f0") == chat_id
    assert split_folder_session_id(chat_id) == (chat_id, "f0")
    child = folder_session_id(chat_id, "f2")
    assert split_folder_session_id(child) == (chat_id, "f2")
    assert looks_like_folder_session_id(child)
    assert not looks_like_folder_session_id(chat_id)


def test_a_folder_grant_needs_a_real_fingerprint():
    with pytest.raises(ValueError):
        LocalFolderGrant(
            folder_id="f1",
            directory_ref="dir-2",
            allowed_root="/work/two",
            root_fingerprint="short",
            root_grant="g",
        )
