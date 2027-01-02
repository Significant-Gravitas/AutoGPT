"""Start a Local PC conversation from a saved project, and manage projects."""

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock
from fastapi import HTTPException

from backend.api.features.chat import routes as chat_routes
from backend.api.features.local_executor import gating
from backend.api.features.local_executor import routes as executor_routes
from backend.copilot import local_projects
from backend.copilot.local_projects import LocalProject, LocalProjectInput
from backend.copilot.model import (
    ChatSession,
    LocalExecutionTargetMetadata,
    PublicChatSessionMetadata,
    _same_local_start,
)
from backend.copilot.tools.local_pc_machine import (
    MachineControlError,
    MachineSessionBinding,
)
from backend.copilot.tools.local_pc_shim import ShimHello
from backend.util.feature_flag import Flag

FOLDERS = ["/work/api", "/work/web", "/work/docs"]


class _World:
    """A computer, a project table and a chat table the routes run against."""

    def __init__(self, mocker: pytest_mock.MockerFixture) -> None:
        self.present = list(FOLDERS)
        # Listed in the browser, but the computer refuses to share them.
        self.unshareable: set[str] = set()
        # Listed under one path, shared by the computer as another (a symlink).
        self.links: dict[str, str] = {}
        self.rows: dict[str, ChatSession] = {}
        self.attached: dict[str, MachineSessionBinding] = {}
        self.projects: dict[str, tuple[str, LocalProject]] = {}
        self.presence = SimpleNamespace(connection_id="connection-1")

        async def _rpc(_presence, _kind, payload):
            browse_id = payload.get("browse_id") or "browse-1"
            parent = (payload.get("directory_ref") or "ref:")[4:]
            entries = [
                {"directory_ref": f"ref:{p}", "name": p, "path": p}
                for p in self.present
                if parent == "" and p.count("/") == 1 or p.startswith(parent + "/")
            ]
            if parent == "":
                entries = [
                    {"directory_ref": "ref:/work", "name": "work", "path": "/work"}
                ]
            else:
                entries = [
                    {"directory_ref": f"ref:{p}", "name": p, "path": p}
                    for p in self.present
                    if p.rsplit("/", 1)[0] == parent
                ]
            return {"payload": {"browse_id": browse_id, "entries": entries}}

        async def _attach(_presence, *, session_id, browse_id, directory_ref):
            path = directory_ref[4:]
            if path in self.unshareable:
                raise MachineControlError(
                    "DIRECTORY_UNAVAILABLE", "read-only", refused=True
                )
            if path not in self.present:
                raise MachineControlError("DIRECTORY_REFERENCE_INVALID", "unknown")
            binding = MachineSessionBinding(
                session_id=session_id,
                allowed_root=self.links.get(path, path),
                fingerprint="a" * 64,
                revision=1,
                root_grant=f"grant-for-{session_id}",
            )
            self.attached[session_id] = binding
            return binding

        async def _detach(_presence, session_id):
            self.attached.pop(session_id, None)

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

        async def _get_project(user_id, project_id):
            owner, project = self.projects.get(project_id, (None, None))
            return project if owner == user_id else None

        async def _update_folders(session_id, user_id, change):
            row = self.rows.get(session_id)
            if row is None or row.user_id != user_id:
                return None
            row.metadata.local_folders = change(list(row.metadata.local_folders))
            return row.metadata.local_folders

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
        manager.close_existing_session = AsyncMock()

        base = "backend.api.features.chat.routes."
        for name, value in {
            "is_local_executor_enabled": AsyncMock(return_value=True),
            "is_local_projects_enabled": AsyncMock(return_value=True),
            "get_machine_presence": AsyncMock(return_value=self.presence),
            "attach_machine_session": AsyncMock(side_effect=_attach),
            "detach_machine_session": AsyncMock(side_effect=_detach),
            "activate_machine_session": AsyncMock(side_effect=lambda p, b: b),
            "create_chat_session": AsyncMock(side_effect=_create),
            "update_session_local_folders": AsyncMock(side_effect=_update_folders),
            "delete_chat_session": AsyncMock(return_value=True),
            "get_shim_manager": MagicMock(return_value=manager),
            "get_project": AsyncMock(side_effect=_get_project),
        }.items():
            mocker.patch(base + name, value)
        mocker.patch(
            base + "ChatConfig",
            return_value=SimpleNamespace(
                local_pc_executor_oauth_client_id="autogpt-local-executor"
            ),
        )
        mocker.patch.object(local_projects, "machine_rpc", side_effect=_rpc)

    def add_project(
        self,
        user_id: str = "user-1",
        *,
        project_id: str = "project-1",
        machine_id: str = "machine-1",
        folders: list[str] | None = None,
    ) -> LocalProject:
        body = LocalProjectInput.model_validate(
            {
                "name": "Shop",
                "machine_id": machine_id,
                "folders": [{"path": p} for p in (folders or FOLDERS)],
                "environments": [
                    {
                        "label": "API venv",
                        "kind": "python_venv",
                        "path": "/work/api/.venv",
                    }
                ],
            }
        )
        now = datetime.now(timezone.utc)
        project = LocalProject(
            id=project_id,
            name=body.name,
            machine_id=body.machine_id,
            folders=body.folders,
            environments=body.environments,
            created_at=now,
            updated_at=now,
        )
        self.projects[project_id] = (user_id, project)
        return project

    async def start(
        self,
        project_id: str = "project-1",
        user_id: str = "user-1",
        session_id: str | None = None,
    ):
        return await chat_routes._create_local_chat_session(
            user_id=user_id,
            session_id=session_id,
            organization_id=None,
            team_id=None,
            dry_run=False,
            target=chat_routes.LocalExecutionTargetRequest(
                machine_id="machine-1",
                expected_connection_id="connection-1",
                project_id=project_id,
            ),
        )


@pytest.fixture
def world(mocker: pytest_mock.MockerFixture) -> _World:
    return _World(mocker)


def _code(refusal: HTTPException) -> str | None:
    detail: Any = refusal.detail
    return detail.get("code") if isinstance(detail, dict) else None


def _roots(session: ChatSession) -> list[str]:
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    return [target.allowed_root] + [
        f.allowed_root for f in session.metadata.local_folders
    ]


# ---- pick at start ---- #


@pytest.mark.asyncio
async def test_a_project_starts_with_all_its_folders_and_no_browsing(world: _World):
    world.add_project()

    session = await world.start()

    assert _roots(session) == FOLDERS
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert target.project.project_id == "project-1"
    assert target.project.name == "Shop"
    assert [e.label for e in target.project.environments] == ["API venv"]
    assert target.project.missing_folders == []
    # Each folder has its own grant, as a picked folder does.
    assert [f.root_grant for f in session.metadata.local_folders] == [
        f"grant-for-{session.session_id}-f1",
        f"grant-for-{session.session_id}-f2",
    ]


@pytest.mark.asyncio
async def test_the_project_name_and_environments_reach_the_browser(world: _World):
    world.add_project()

    session = await world.start()

    public = PublicChatSessionMetadata.from_internal(session.metadata, for_creator=True)
    assert public.execution_target.kind == "local"
    assert public.execution_target.project is not None
    assert public.execution_target.project.name == "Shop"
    assert "grant" not in public.model_dump_json()


# ---- the missing folder case ---- #


@pytest.mark.asyncio
async def test_a_missing_folder_is_named_and_the_rest_still_start(world: _World):
    world.add_project()
    world.present.remove("/work/web")

    session = await world.start()

    assert _roots(session) == ["/work/api", "/work/docs"]
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert target.project.missing_folders == ["/work/web"]


@pytest.mark.asyncio
async def test_the_first_folder_missing_starts_with_the_next(world: _World):
    world.add_project()
    world.present.remove("/work/api")

    session = await world.start()

    assert _roots(session) == ["/work/web", "/work/docs"]


@pytest.mark.asyncio
async def test_a_first_folder_that_cannot_be_shared_starts_with_the_next(
    world: _World,
):
    world.add_project()
    world.unshareable.add("/work/api")

    session = await world.start()

    assert _roots(session) == ["/work/web", "/work/docs"]
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert target.project.missing_folders == ["/work/api"]


@pytest.mark.asyncio
async def test_a_later_folder_that_cannot_be_shared_is_left_out(world: _World):
    world.add_project()
    world.unshareable.add("/work/web")

    session = await world.start()

    assert _roots(session) == ["/work/api", "/work/docs"]
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert target.project.missing_folders == ["/work/web"]


@pytest.mark.asyncio
async def test_no_folder_that_can_be_shared_refuses_and_says_which(world: _World):
    world.add_project()
    world.unshareable.update(FOLDERS)

    with pytest.raises(HTTPException) as refused:
        await world.start()

    assert refused.value.status_code == 409
    assert refused.value.detail["code"] == "PROJECT_FOLDERS_MISSING"
    assert refused.value.detail["missing_folders"] == FOLDERS
    assert world.rows == {}
    assert world.attached == {}


@pytest.mark.asyncio
async def test_no_folder_found_refuses_and_says_which(world: _World):
    world.add_project()
    world.present.clear()

    with pytest.raises(HTTPException) as refused:
        await world.start()

    assert refused.value.status_code == 409
    assert refused.value.detail["code"] == "PROJECT_FOLDERS_MISSING"
    assert refused.value.detail["missing_folders"] == FOLDERS
    assert world.rows == {}
    assert world.attached == {}


# ---- per-user isolation ---- #


@pytest.mark.asyncio
async def test_two_paths_to_one_folder_start_the_chat_with_it_once(world: _World):
    world.links["/work/web"] = "/work/api"
    world.add_project()

    session = await world.start()

    assert _roots(session) == ["/work/api", "/work/docs"]
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert target.project.missing_folders == []


@pytest.mark.asyncio
async def test_another_users_project_cannot_be_started(world: _World):
    world.add_project("user-1")

    with pytest.raises(HTTPException) as refused:
        await world.start(user_id="user-2")

    assert refused.value.status_code == 409
    assert _code(refused.value) == "PROJECT_UNAVAILABLE"
    assert world.rows == {}
    assert world.attached == {}


@pytest.mark.asyncio
async def test_a_project_for_another_computer_is_refused(world: _World):
    world.add_project(machine_id="machine-2")

    with pytest.raises(HTTPException) as refused:
        await world.start()

    assert refused.value.status_code == 409
    assert _code(refused.value) == "PROJECT_UNAVAILABLE"
    assert world.attached == {}


@pytest.mark.asyncio
async def test_a_retried_project_start_adopts_the_chat_it_made(
    world: _World, mocker: pytest_mock.MockerFixture
):
    async def _get_chat_session(session_id, user_id=None):
        return world.rows.get(session_id)

    mocker.patch(
        "backend.copilot.model.get_chat_session", side_effect=_get_chat_session
    )
    world.add_project()
    first = await world.start(session_id="client-session-1")
    attached = dict(world.attached)

    again = await world.start(session_id="client-session-1")

    assert again is first
    assert world.attached == attached


@pytest.mark.asyncio
async def test_a_folder_the_computer_does_not_list_is_never_granted(world: _World):
    # Saved by hand, never offered by the computer's browser.
    world.add_project(folders=["/etc"])

    with pytest.raises(HTTPException) as refused:
        await world.start()

    assert refused.value.status_code == 409
    assert world.attached == {}


# ---- editing changes the next conversation only ---- #


@pytest.mark.asyncio
async def test_editing_a_project_leaves_a_running_conversation_alone(world: _World):
    world.add_project()
    running = await world.start()

    world.add_project(folders=["/work/api"])
    nxt = await world.start()

    assert _roots(running) == FOLDERS
    assert _roots(nxt) == ["/work/api"]
    target = running.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert [f.path for f in world.projects["project-1"][1].folders] == ["/work/api"]


# ---- chats without a project, the request, and retries ---- #


@pytest.mark.asyncio
async def test_a_chat_without_a_project_works_as_before(world: _World):
    session = await chat_routes._create_local_chat_session(
        user_id="user-1",
        organization_id=None,
        team_id=None,
        dry_run=False,
        target=chat_routes.LocalExecutionTargetRequest(
            machine_id="machine-1",
            expected_connection_id="connection-1",
            browse_id="browse-1",
            directory_ref="ref:/work/api",
        ),
    )

    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is None
    assert _roots(session) == ["/work/api"]


def test_a_project_start_does_not_take_folders():
    with pytest.raises(ValueError):
        chat_routes.LocalExecutionTargetRequest(
            machine_id="machine-1",
            expected_connection_id="connection-1",
            project_id="project-1",
            browse_id="b",
            directory_ref="d",
        )


def test_a_start_needs_a_project_or_a_folder():
    with pytest.raises(ValueError):
        chat_routes.LocalExecutionTargetRequest(
            machine_id="machine-1", expected_connection_id="connection-1"
        )


def _target(project_id: str | None, directory_ref: str = "d") -> Any:
    snapshot = None
    if project_id:
        snapshot = {"project_id": project_id, "name": "Shop"}
    return LocalExecutionTargetMetadata.model_validate(
        {
            "machine_id": "machine-1",
            "directory_ref": directory_ref,
            "allowed_root": "/work/api",
            "root_fingerprint": "a" * 64,
            "root_grant": "grant",
            "revision": 1,
            "project": snapshot,
        }
    )


def test_a_retry_of_a_project_start_is_the_same_start():
    assert _same_local_start(_target("project-1", "old-ref"), None, "project-1")
    assert not _same_local_start(_target("project-1"), None, "project-2")
    assert not _same_local_start(_target(None), None, "project-1")


def test_a_picked_folder_retry_is_not_taken_for_a_project_start():
    assert _same_local_start(_target(None, "d"), "d", None)
    assert not _same_local_start(_target("project-1", "d"), "d", None)
    assert not _same_local_start(_target(None, "d"), "other", None)


# ---- the settings routes ---- #


class _Store:
    """The project store, in memory, for the settings routes."""

    def __init__(self, mocker: pytest_mock.MockerFixture) -> None:
        self.rows: dict[str, tuple[str, LocalProject]] = {}
        base = "backend.api.features.local_executor.routes."

        async def _create(user_id, data):
            now = datetime.now(timezone.utc)
            project = LocalProject(
                id=f"p{len(self.rows) + 1}",
                name=data.name,
                machine_id=data.machine_id,
                folders=data.folders,
                environments=data.environments,
                created_at=now,
                updated_at=now,
            )
            self.rows[project.id] = (user_id, project)
            return project

        async def _list(user_id):
            return [p for owner, p in self.rows.values() if owner == user_id]

        async def _get(user_id, project_id):
            owner, project = self.rows.get(project_id, (None, None))
            return project if owner == user_id else None

        async def _update(user_id, project_id, data):
            current = await _get(user_id, project_id)
            if current is None:
                return None
            updated = current.model_copy(
                update={
                    "name": data.name,
                    "folders": data.folders,
                    "environments": data.environments,
                }
            )
            self.rows[project_id] = (user_id, updated)
            return updated

        async def _delete(user_id, project_id):
            if await _get(user_id, project_id) is None:
                return False
            del self.rows[project_id]
            return True

        for name, value in {
            "create_project": _create,
            "list_projects": _list,
            "get_project": _get,
            "update_project": _update,
            "delete_project": _delete,
            "is_local_projects_enabled": AsyncMock(return_value=True),
        }.items():
            mocker.patch(base + name, value)


def _body(name: str = "Shop") -> LocalProjectInput:
    return LocalProjectInput.model_validate(
        {
            "name": name,
            "machine_id": "machine-1",
            "folders": [{"path": "/work/api"}],
            "environments": [{"label": "venv", "path": "/work/api/.venv"}],
        }
    )


@pytest.mark.asyncio
async def test_create_edit_and_delete_from_settings(mocker: pytest_mock.MockerFixture):
    _Store(mocker)

    created = await executor_routes.create_local_project(_body(), "user-1")
    edited = await executor_routes.update_local_project(
        created.id, _body("Shop v2"), "user-1"
    )
    listed = await executor_routes.list_local_projects("user-1")
    await executor_routes.delete_local_project(created.id, "user-1")

    assert edited.name == "Shop v2"
    assert [p.name for p in listed] == ["Shop v2"]
    assert await executor_routes.list_local_projects("user-1") == []


@pytest.mark.asyncio
async def test_settings_routes_never_reach_another_users_project(
    mocker: pytest_mock.MockerFixture,
):
    _Store(mocker)
    created = await executor_routes.create_local_project(_body(), "user-1")

    assert await executor_routes.list_local_projects("user-2") == []
    for call in (
        executor_routes.get_local_project(created.id, "user-2"),
        executor_routes.update_local_project(created.id, _body("Taken"), "user-2"),
        executor_routes.delete_local_project(created.id, "user-2"),
    ):
        with pytest.raises(HTTPException) as refused:
            await call
        assert refused.value.status_code == 404
    still = await executor_routes.get_local_project(created.id, "user-1")
    assert still.name == "Shop"


@pytest.mark.asyncio
async def test_too_many_projects_is_a_conflict(mocker: pytest_mock.MockerFixture):
    _Store(mocker)
    mocker.patch(
        "backend.api.features.local_executor.routes.create_project",
        side_effect=local_projects.TooManyProjectsError("full"),
    )

    with pytest.raises(HTTPException) as refused:
        await executor_routes.create_local_project(_body(), "user-1")

    assert refused.value.status_code == 409


@pytest.mark.asyncio
async def test_settings_routes_follow_the_rollout_flag(
    mocker: pytest_mock.MockerFixture,
):
    _Store(mocker)
    mocker.patch(
        "backend.api.features.local_executor.routes.is_local_projects_enabled",
        AsyncMock(return_value=False),
    )

    for call in (
        executor_routes.list_local_projects("user-1"),
        executor_routes.create_local_project(_body(), "user-1"),
        executor_routes.get_local_project("p1", "user-1"),
        executor_routes.update_local_project("p1", _body(), "user-1"),
        executor_routes.delete_local_project("p1", "user-1"),
    ):
        with pytest.raises(HTTPException) as refused:
            await call
        assert refused.value.status_code == 404


@pytest.mark.asyncio
async def test_a_project_does_not_start_a_chat_with_projects_off(
    world: _World, mocker: pytest_mock.MockerFixture
):
    world.add_project()
    mocker.patch(
        "backend.api.features.chat.routes.is_local_projects_enabled",
        AsyncMock(return_value=False),
    )

    with pytest.raises(HTTPException) as refused:
        await world.start()

    assert _code(refused.value) == "PROJECT_UNAVAILABLE"
    assert world.attached == {}
    assert world.rows == {}


@pytest.mark.parametrize(
    "on, enabled",
    [
        (set(), False),
        ({Flag.LOCAL_PC_EXECUTOR}, False),
        ({Flag.LOCAL_PC_PROJECTS}, False),
        ({Flag.LOCAL_PC_EXECUTOR, Flag.LOCAL_PC_PROJECTS}, True),
    ],
)
@pytest.mark.asyncio
async def test_projects_need_local_pc_and_their_own_flag(
    mocker: pytest_mock.MockerFixture, on: set[Flag], enabled: bool
):
    async def _is_on(flag, user_id, default=False):
        return flag in on

    mocker.patch.object(gating, "is_feature_enabled", side_effect=_is_on)

    assert await gating.is_local_projects_enabled("user-1") is enabled


@pytest.mark.asyncio
async def test_one_folder_saved_under_two_spellings_starts_the_chat_with_it_once(
    world: _World,
):
    world.add_project(folders=["/work/api", "/work/web", "/work/web/"])

    session = await world.start()

    assert _roots(session) == ["/work/api", "/work/web"]
    target = session.metadata.execution_target
    assert isinstance(target, LocalExecutionTargetMetadata)
    assert target.project is not None
    assert target.project.missing_folders == []
