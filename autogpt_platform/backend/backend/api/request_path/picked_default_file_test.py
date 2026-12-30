"""A file input's default is a file somebody picked, saved and read through the real app
and Postgres. Those who may use the sign-in it was picked with see the file, wherever the
workflow is read, and run it; anyone else sees the field empty and picks their own."""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import (
    APIKeyPermission,
    GrantCapability,
    GrantPrincipalType,
    OwnerType,
    SubmissionStatus,
)
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.library import db as library_db
from backend.api.features.library._get_many import get_library_agents_by_ids
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.google import sheets
from backend.blocks.google._drive import GoogleDriveFile
from backend.blocks.io import AgentGoogleDriveFileInputBlock, AgentInputBlock
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManagerAsyncClient
from backend.data.execution import ExecutionContext, GraphExecution
from backend.data.model import OAuth2Credentials
from backend.data.org_credit import OrgCreditModel
from backend.data.profile import ensure_profile
from backend.executor import scheduler
from backend.executor import utils as execution_utils
from backend.integrations import picked_files
from backend.integrations.credential_scope import TeamExpertActor, acting_as
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.exceptions import (
    PICKED_FILES_UNAVAILABLE_MESSAGE,
    GraphValidationError,
)
from backend.util.json import SafeJson
from backend.util.service import get_service_client

pytestmark = pytest.mark.asyncio(loop_scope="session")

INPUT = "Plan"


class Scene(BaseModel):
    """A team's workflow, with a file its maker picked, another member of the team, and
    the organization's owner, who isn't in it."""

    owner: Account
    maker: Account
    member: Account
    org_id: str
    general: str
    team_id: str
    sign_in: str
    graph_id: str
    entry_id: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)

    def expert(self) -> TeamExpertActor:
        """An expert of the team's, at work for the member."""
        return TeamExpertActor(
            expert_id="expert",
            organization_id=self.org_id,
            team_id=self.team_id,
            user_id=self.member.user_id,
        )


@pytest.fixture(autouse=True)
def app_settings(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    mocker.patch.object(sheets, "GOOGLE_SHEETS_DISABLED", False)
    mocker.patch.object(execution_utils, "_require_run_entitlement", AsyncMock())
    queue = MagicMock(publish_message=AsyncMock())
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    api: httpx.AsyncClient, accounts: Accounts, no_schedules: None
) -> AsyncIterator[Scene]:
    owner, maker, member = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    for person in (maker, member):
        await accounts.join(person, org_id, general)
    team_id = await accounts.team(org_id, maker)
    await prisma.teammember.update_many(
        where={"teamId": team_id, "userId": maker.user_id}, data={"isAdmin": True}
    )
    await prisma.teammember.create(data={"teamId": team_id, "userId": member.user_id})
    sign_in = await _connect_google(maker, org_id)
    graph_id = await _save(api, maker.headers(org_id, team_id), _workflow(sign_in))
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id}
    )
    yield Scene(
        owner=owner,
        maker=maker,
        member=member,
        org_id=org_id,
        general=general,
        team_id=team_id,
        sign_in=sign_in,
        graph_id=graph_id,
        entry_id=entry.id,
    )


async def test_a_picked_default_is_saved_and_read_back(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    me = await accounts.personal()
    sign_in = await _connect_google(me, me.org_id)

    graph_id = await _save(api, me.headers(), _workflow(sign_in))

    read = await api.get(f"/api/graphs/{graph_id}", headers=me.headers())
    assert read.status_code == 200, read.text
    assert read.json()["input_schema"]["properties"][INPUT]["default"] == _file(sign_in)


async def test_its_file_is_for_those_who_may_use_its_sign_in(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    async def seen(person: Account) -> dict[str, str | None]:
        return await _seen(api, scene, person)

    shown: dict[str, str | None] = dict.fromkeys(READS, scene.sign_in)
    hidden: dict[str, str | None] = dict.fromkeys(READS)
    assert (await seen(scene.maker), await seen(scene.member)) == (shown, hidden)

    await _give(api, scene)

    assert (await seen(scene.maker), await seen(scene.member)) == (shown, shown)

    # It is the team's now: whoever leaves the team loses it, and it stays with the rest.
    await prisma.teammember.delete_many(
        where={"teamId": scene.team_id, "userId": scene.maker.user_id}
    )
    assert await seen(scene.member) == shown
    left = await api.get(
        f"/api/graphs/{scene.graph_id}", headers=scene.maker.signed_in()
    )
    assert left.status_code == 404, left.text


async def test_a_member_runs_it_with_the_sign_in_their_team_was_given(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    async def run() -> httpx.Response:
        return await api.post(
            f"/api/graphs/{scene.graph_id}/execute/1",
            json={"inputs": {}, "credentials_inputs": {}},
            headers=scene.headers(scene.member),
        )

    refused = await run()
    assert refused.status_code == 400, refused.text
    assert not await _runs(scene.graph_id)

    await _give(api, scene)

    started = await run()
    assert started.status_code == 200, started.text
    [run_of] = await _runs(scene.graph_id)
    assert run_of.user_id == scene.member.user_id


async def test_while_a_sign_in_cannot_be_checked_no_file_is_lost(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The builder saves back what it was given, so the workflow isn't given without the
    files. Lists and entries, which nobody saves back, show the field empty."""
    await _give(api, scene)
    headers, path = scene.headers(scene.member), f"/api/graphs/{scene.graph_id}"
    access = picked_files.shared_credential_access_db()
    with monkeypatch.context() as down:
        down.setattr(access, "usable_credential_ids", AsyncMock(side_effect=OSError))
        refused = [
            await api.get(path, headers=headers),
            await api.get(f"{path}/versions/1", headers=headers),
            await api.get(f"{path}/versions", headers=headers),
            await _member_saves(api, scene, _workflow(scene.sign_in)),
        ]
        entry = await api.get(f"/api/library/agents/{scene.entry_id}", headers=headers)
    assert {(answer.status_code, answer.json()["detail"]) for answer in refused} == {
        (503, PICKED_FILES_UNAVAILABLE_MESSAGE)
    }
    assert "default" not in entry.json()["input_schema"]["properties"][INPUT]
    assert not await prisma.agentgraph.count(where={"id": scene.graph_id, "version": 2})

    opened = await _opened(api, scene, scene.member)
    saved = await _member_saves(api, scene, {**opened, "name": "Another name"})

    assert saved.status_code == 200, saved.text
    assert await _stored(scene.graph_id, 2) == [_file(scene.sign_in)] * 2


async def test_a_sign_in_the_organization_has_shows_its_file_until_it_is_removed(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Given by the organization's owner, who picked the file too."""
    sign_in = await _connect_google(scene.owner, scene.org_id)
    in_general = scene.owner.headers(scene.org_id, scene.general)
    graph_id = await _save(api, in_general, _workflow(sign_in))
    given = await api.post(
        f"/api/integrations/credentials/{sign_in}/give",
        json={"team_id": None, "confirm_sign_in": True},
        headers=in_general,
    )
    assert given.status_code == 200, given.text

    async def shown() -> str | None:
        read = await api.get(
            f"/api/graphs/{graph_id}",
            headers=scene.member.headers(scene.org_id, scene.general),
        )
        return _default(read.json())

    assert await shown() == sign_in
    removed = await api.delete(
        f"/api/integrations/shared-credentials/{sign_in}", headers=in_general
    )
    assert removed.status_code == 200, removed.text
    assert await shown() is None


async def test_a_sign_in_another_team_has_shows_no_file(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    others = await accounts.team(scene.org_id, scene.maker)
    await prisma.teammember.update_many(
        where={"teamId": others, "userId": scene.maker.user_id}, data={"isAdmin": True}
    )

    await _give(api, scene, others)

    hidden = dict.fromkeys(READS)
    assert await _seen(api, scene, scene.member) == hidden
    assert await _seen(api, scene, scene.maker) == dict.fromkeys(READS, scene.sign_in)


async def test_a_teams_entry_is_nobodys_own(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Of a workflow its reader owns, picked with a sign-in they have removed since: the
    workflow still shows them their file, the team's entry of it shows nobody's."""
    own = {"ownerType": OwnerType.USER, "userId": scene.maker.user_id}
    await prisma.agentgraph.update_many(where={"id": scene.graph_id}, data={**own})
    await (
        IntegrationCredentialsManager()
        .scoped(scene.org_id)
        .delete(scene.maker.user_id, scene.sign_in)
    )

    seen = await _seen(api, scene, scene.maker)

    in_library = {read for read in READS if read.startswith("library")}
    assert {read for read, sign_in in seen.items() if sign_in is None} == in_library


async def test_an_entry_from_the_marketplace_shows_a_file_its_reader_may_use(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The team's workflow is listed, and the member has an entry of it of their own."""
    listed = await _published(scene.maker, scene.graph_id)
    headers = scene.headers(scene.member)
    try:
        await prisma.libraryagent.create(
            data={
                "userId": scene.member.user_id,
                "agentGraphId": scene.graph_id,
                "agentGraphVersion": 1,
                "organizationId": scene.org_id,
                "teamId": scene.team_id,
            }
        )

        async def shown() -> str | None:
            read = await api.get(
                f"/api/library/agents/marketplace/{listed}", headers=headers
            )
            assert read.status_code == 200, read.text
            return _default(read.json())

        assert await shown() is None
        await _give(api, scene)
        assert await shown() == scene.sign_in
    finally:
        # A workflow can't be deleted while a listing names it.
        await prisma.storelisting.delete_many(where={"agentGraphId": scene.graph_id})


async def test_a_page_asks_once_and_only_about_picked_files(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    others = await _connect_google(scene.maker, scene.org_id)
    ordinary = graph_db.Node(
        block_id=AgentInputBlock().id,
        input_default={"name": "Any", "value": {"_credentials_id": "made-up"}},
    )
    workflow = _workflow(others)
    workflow["nodes"].append(ordinary.model_dump(mode="json"))
    graph_id = await _save(api, scene.headers(scene.maker), workflow)
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id}
    )
    assert ordinary.input_default["value"] in await _stored(graph_id, 1)
    asked = mocker.spy(
        picked_files.shared_credential_access_db(), "usable_credential_ids"
    )

    page = await api.get(
        "/api/library/agents/batch",
        params={"ids": [scene.entry_id, entry.id]},
        headers=scene.headers(scene.member),
    )

    assert len(page.json()) == 2
    asked.assert_awaited_once_with(
        scene.member.user_id, scene.org_id, sorted([scene.sign_in, others])
    )


async def test_a_workflow_that_runs_it_keeps_no_copy_of_its_default(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The builder copies its input schema, as the library gives it, into the step."""
    headers = scene.headers(scene.maker)
    entry = await api.get(f"/api/library/agents/{scene.entry_id}", headers=headers)
    schema = entry.json()["input_schema"]
    assert schema["properties"][INPUT]["default"] == _file(scene.sign_in)
    runs_it = graph_db.Node(
        block_id=AgentExecutorBlock().id,
        input_default={
            "user_id": "",
            "graph_id": scene.graph_id,
            "graph_version": 1,
            "inputs": {},
            "input_schema": schema,
            "output_schema": {},
        },
    )
    outer = graph_db.Graph(name="Outer", description="", nodes=[runs_it])
    outer_id = await _save(api, headers, outer.model_dump(mode="json"))

    [step] = await prisma.agentnode.find_many(where={"agentGraphId": outer_id})
    copied = dict(step.constantInput)["input_schema"]
    assert "file-1" not in str(copied)
    del schema["properties"][INPUT]["default"]
    assert copied == schema


@pytest.mark.parametrize("place", ["a teammate's entry", "a share"])
async def test_a_persons_own_workflow_shows_others_no_file_in_the_library(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene, place: str
) -> None:
    """An older one, whose maker still owns it, and an entry of their own."""
    team = scene.team_id
    if place == "a share":
        team = await accounts.team(scene.org_id, scene.maker)
    graph_id = await _save(
        api, scene.maker.headers(scene.org_id, team), _workflow(scene.sign_in)
    )
    own = {"ownerType": OwnerType.USER, "userId": scene.maker.user_id}
    await prisma.agentgraph.update_many(where={"id": graph_id}, data={**own})
    await prisma.libraryagent.update_many(
        where={"agentGraphId": graph_id}, data={**own}
    )
    if place == "a share":
        await prisma.agentgraphgrant.create(
            data={
                "agentGraphId": graph_id,
                "agentGraphVersion": 1,
                "organizationId": scene.org_id,
                "principalType": GrantPrincipalType.TEAM,
                "principalId": scene.team_id,
                "capability": GrantCapability.EXECUTE,
                "createdByUserId": scene.maker.user_id,
            }
        )

    async def shown(person: Account, team_id: str) -> str | None:
        read = await api.get(
            f"/api/library/agents/by-graph/{graph_id}",
            headers=person.headers(scene.org_id, team_id),
        )
        assert read.status_code == 200, read.text
        return _default(read.json())

    try:
        assert await shown(scene.maker, team) == scene.sign_in
        assert await shown(scene.member, scene.team_id) is None
        await _give(api, scene)
        assert await shown(scene.member, scene.team_id) == scene.sign_in
        if place == "a share":
            for path in ("", "/versions/1"):
                read = await api.get(
                    f"/api/graphs/{graph_id}{path}", headers=scene.headers(scene.member)
                )
                assert _default(read.json()) == scene.sign_in
                assert read.json()["organization_id"] is None
    finally:
        # A workflow can't be deleted while a grant names it.
        await prisma.agentgraphgrant.delete_many(where={"agentGraphId": graph_id})


async def test_a_teams_expert_is_shown_no_picked_file_from_another_process(
    api: httpx.AsyncClient, scene: Scene, database_service: None
) -> None:
    """Otto's process reads through the database manager."""
    await _give(api, scene)

    async def shown() -> set[str | None]:
        where = {"organization_id": scene.org_id}
        person = scene.member.user_id
        # Not the process's own, which an earlier test may have made for another port.
        async with get_service_client(DatabaseManagerAsyncClient) as db:
            graph = await db.get_graph(scene.graph_id, None, person, **where)
            entry = await db.get_library_agent(scene.entry_id, person, **where)
        assert graph is not None
        return {_default(read.model_dump(mode="json")) for read in (graph, entry)}

    assert await shown() == {scene.sign_in}
    with acting_as(scene.expert()):
        assert await shown() == {None}


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("way", ["by hand", "schedule", "dry run"])
async def test_a_run_takes_the_default_only_for_who_may_use_its_sign_in(
    api: httpx.AsyncClient, scene: Scene, way: str, given: bool
) -> None:
    """The default is handed to a step, which has no file of its own."""
    graph_id = await _save(api, scene.headers(scene.maker), _handing_on(scene.sign_in))
    if given:
        await _give(api, scene)

    answer = await _start(api, scene, graph_id, way)

    runs = await _runs(graph_id)
    if given:
        assert [run.inputs for run in runs] == [{INPUT: _file(scene.sign_in)}]
    elif way == "dry run":
        assert [run.inputs for run in runs] == [{INPUT: None}]
    else:
        assert runs == []
    if way != "dry run":
        assert ("an account you can't use" in answer) is not given
    if not given:
        assert "file-1" not in answer


async def test_a_dry_run_records_no_file_of_a_step_either(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _start(api, scene, scene.graph_id, "dry run")

    [run] = await prisma.agentgraphexecution.find_many(
        where={"agentGraphId": scene.graph_id}
    )
    recorded = await api.get(
        f"/api/graphs/{scene.graph_id}/executions/{run.id}",
        headers=scene.headers(scene.member),
    )
    assert recorded.status_code == 200, recorded.text
    assert "file-1" not in recorded.text
    # What the later steps, and a run that is resumed, go by.
    left_out = [set(mask.items()) for mask in dict(run.nodesInputMasks or {}).values()]
    assert sorted(map(str, left_out)) == [
        "{('spreadsheet', None)}",
        "{('value', None)}",
    ]


async def test_a_run_says_so_when_the_sign_in_cannot_be_checked(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    graph_id = await _save(api, scene.headers(scene.maker), _handing_on(scene.sign_in))
    await _give(api, scene)
    mocker.patch(
        "backend.executor.run_credentials.shared_credential_access_db",
        return_value=MagicMock(
            get_usable_shared_credential=AsyncMock(side_effect=OSError("db-host-7"))
        ),
    )

    answer = await _start(api, scene, graph_id, "by hand")

    assert "can't be checked right now" in answer and "db-host-7" not in answer
    assert await _runs(graph_id) == []


@pytest.mark.parametrize("given", [True, False])
async def test_a_file_handed_to_another_workflow_goes_by_the_same_rule(
    api: httpx.AsyncClient, scene: Scene, given: bool
) -> None:
    """The step that runs it has a form of its own, where the maker picked the file."""
    maker, member = scene.headers(scene.maker), scene.headers(scene.member)
    outer = _running(scene.graph_id, inputs={INPUT: _file(scene.sign_in), "Note": "x"})
    outer_id = await _save(api, maker, outer)
    if given:
        await _give(api, scene)
    path = f"/api/graphs/{outer_id}"

    async def handed_on(headers: dict[str, str], version: int, **params: Any) -> Any:
        read = await api.get(
            f"{path}/versions/{version}", params=params, headers=headers
        )
        [step] = read.json()["nodes"]
        return step["input_default"]["inputs"]

    whole = {INPUT: _file(scene.sign_in), "Note": "x"}
    shown = whole if given else {"Note": "x"}
    assert await handed_on(maker, 1) == whole
    assert await handed_on(member, 1) == shown
    assert await handed_on(maker, 1, for_export=True) == {"Note": "x"}

    started = await _start(api, scene, outer_id, "by hand")
    assert ("an account you can't use" in started) is not given
    await _start(api, scene, outer_id, "dry run")
    masks = [
        run.nodesInputMasks
        for run in await prisma.agentgraphexecution.find_many(
            where={"agentGraphId": outer_id}, order={"createdAt": "asc"}
        )
    ]
    assert [str(mask or "") for mask in masks] == (
        ["", ""] if given else [str({_only_key(masks[0]): {INPUT: None}})]
    )

    opened = (await api.get(f"{path}/versions/1", headers=member)).json()
    saved = await api.put(
        path, json={**opened, "version": 2, "name": "Another name"}, headers=member
    )
    assert saved.status_code == 200, saved.text
    assert (await handed_on(maker, 2), await handed_on(member, 2)) == (whole, shown)
    [step] = await prisma.agentnode.find_many(
        where={"agentGraphId": outer_id, "agentGraphVersion": 2}
    )
    assert dict(step.constantInput)["inputs"] == whole


async def test_a_run_inside_another_takes_no_default_its_starter_may_not_use(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The outer one hands it no file, so its own default would apply."""
    graph_id = await _save(api, scene.headers(scene.maker), _handing_on(scene.sign_in))
    outer_id = await _save(api, scene.headers(scene.maker), _running(graph_id, {}))
    await _start(api, scene, outer_id, "by hand")
    [outer] = await _runs(outer_id)

    async def runs_it() -> None:
        await execution_utils.add_graph_execution(
            graph_id=graph_id,
            user_id=scene.member.user_id,
            inputs={},
            execution_context=ExecutionContext(
                user_id=scene.member.user_id,
                graph_id=outer_id,
                graph_exec_id=outer.id,
                parent_execution_id=outer.id,
                organization_id=scene.org_id,
                team_id=scene.team_id,
            ),
            organization_id=scene.org_id,
            team_id=scene.team_id,
        )

    with pytest.raises(GraphValidationError):
        await runs_it()
    assert await _runs(graph_id) == []

    await _give(api, scene)
    await runs_it()
    assert [run.inputs for run in await _runs(graph_id)] == [
        {INPUT: _file(scene.sign_in)}
    ]


async def test_a_marketplace_readers_run_takes_no_file_its_publisher_picked(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    publisher, reader = await accounts.personal(), await accounts.personal()
    sign_in = await _connect_google(publisher, publisher.org_id)
    graph_id = await _save(api, publisher.headers(), _handing_on(sign_in))

    async def run(**inputs: Any) -> httpx.Response:
        return await api.post(
            f"/api/graphs/{graph_id}/execute/1",
            json={"inputs": inputs, "credentials_inputs": {}},
            headers=reader.headers(),
        )

    try:
        added = await api.post(
            "/api/library/agents",
            json={"store_listing_version_id": await _published(publisher, graph_id)},
            headers=reader.headers(),
        )
        assert added.status_code == 201, added.text

        refused = await run()
        assert (refused.status_code, "file-1" in refused.text) == (400, False)
        assert await _runs(graph_id) == []

        own = _file(await _connect_google(reader, reader.org_id))
        started = await run(**{INPUT: own})
        assert started.status_code == 200, started.text
        assert [run.inputs for run in await _runs(graph_id)] == [{INPUT: own}]
    finally:
        # A workflow can't be deleted while a listing names it.
        await prisma.storelisting.delete_many(where={"agentGraphId": graph_id})


@pytest.mark.parametrize("saver", ["member", "a team's expert"])
@pytest.mark.parametrize("way", ["builder", "API key", "Otto"])
async def test_a_save_keeps_the_files_its_saver_is_not_shown(
    api: httpx.AsyncClient, scene: Scene, way: str, saver: str
) -> None:
    """They change the range and the name, and are not shown the files after it either."""
    if saver == "a team's expert":
        await _give(api, scene)
    actor = scene.expert() if saver == "a team's expert" else None

    async def opened(version: int) -> dict[str, Any]:
        with acting_as(actor):
            graph = await graph_db.get_graph(
                scene.graph_id,
                version,
                scene.member.user_id,
                organization_id=scene.org_id,
                team_id=scene.team_id,
            )
        assert graph is not None
        return graph.model_dump(mode="json")

    workflow = await opened(1)
    assert "file-1" not in str(workflow)
    [reads] = [n for n in workflow["nodes"] if "spreadsheet" in n["input_default"]]
    reads["input_default"]["range"] = "C3:D4"

    with acting_as(actor):
        await _saves(api, scene, {**workflow, "name": "Another name"}, way)

    assert await _stored(scene.graph_id, 2) == [_file(scene.sign_in)] * 2
    after = await opened(2)
    assert after["name"] == "Another name"
    assert "C3:D4" in str(after) and "file-1" not in str(after)


async def test_a_save_takes_the_saver_at_their_word_about_what_they_see(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """A member puts a file of their own in one place, and one with a sign-in they may
    not use in the other. Then the maker empties both, and was shown only theirs."""
    theirs = await _connect_google(scene.member, scene.org_id)
    workflow = await _opened(api, scene, scene.member)
    [asks, reads] = sorted(workflow["nodes"], key=lambda n: "range" in str(n))
    asks["input_default"]["value"] = _file(theirs)
    reads["input_default"]["spreadsheet"] = {**_file("somebody's"), "id": "file-2"}

    saved = await _member_saves(api, scene, workflow)
    assert saved.status_code == 200, saved.text
    assert await _stored(scene.graph_id, 2) == [_file(theirs), _file(scene.sign_in)]

    workflow = await _opened(api, scene, scene.maker, version=2)
    for node in workflow["nodes"]:
        for field in ("value", "spreadsheet"):
            if field in node["input_default"]:
                node["input_default"][field] = None
    saved = await api.put(
        f"/api/graphs/{scene.graph_id}",
        json={**workflow, "version": 3},
        headers=scene.headers(scene.maker),
    )
    assert saved.status_code == 200, saved.text
    assert await _stored(scene.graph_id, 3) == [_file(theirs), None]


async def test_a_save_keeps_the_files_of_a_sub_workflow_saved_with_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    maker = scene.headers(scene.maker)
    outer_id = await _save(api, maker, _running(scene.graph_id, {}))
    headers = scene.headers(scene.member)
    outer = (await api.get(f"/api/graphs/{outer_id}", headers=headers)).json()
    inner = await _opened(api, scene, scene.member)

    saved = await api.put(
        f"/api/graphs/{outer_id}",
        json={**outer, "version": 2, "sub_graphs": [{**inner, "name": "Changed"}]},
        headers=headers,
    )

    assert saved.status_code == 200, saved.text
    assert "file-1" not in saved.text
    assert await _stored(scene.graph_id, 2) == [_file(scene.sign_in)] * 2


async def test_a_save_brings_back_no_file_of_another_version(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The maker has taken the files out since. A step of the version before that is
    named beside those of the one that was opened."""
    first = await _opened(api, scene, scene.maker)
    [old] = [n for n in first["nodes"] if "spreadsheet" in n["input_default"]]
    for node in first["nodes"]:
        for field in {"value", "spreadsheet"} & node["input_default"].keys():
            node["input_default"][field] = None
    path, maker = f"/api/graphs/{scene.graph_id}", scene.headers(scene.maker)
    emptied = await api.put(path, json={**first, "version": 2}, headers=maker)
    assert emptied.status_code == 200, emptied.text

    second = await _opened(api, scene, scene.member, version=2)
    second["nodes"].append({**old, "input_default": {"range": "A1:B2"}})
    saved = await _member_saves(api, scene, {**second, "version": 3}, version=3)

    assert saved.status_code == 200, saved.text
    assert await _stored(scene.graph_id, 3) == [None, None, None]


async def test_a_page_goes_by_each_entrys_own_organization(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    """In another one, where the maker and the member are too, nobody has the sign-in."""
    owner = await accounts.personal()
    other_org, general = await accounts.team_org(owner)
    for person in (scene.maker, scene.member):
        await accounts.join(person, other_org, general)
    there = scene.maker.headers(other_org, general)
    graph_id = await _save(api, there, _workflow(scene.sign_in))
    # As a copy from before the save checked it: the save took the files out.
    for node in await prisma.agentnode.find_many(where={"agentGraphId": graph_id}):
        kept = dict(node.constantInput)
        kept["value" if "name" in kept else "spreadsheet"] = _file(scene.sign_in)
        await prisma.agentnode.update(
            where={"id": node.id}, data={"constantInput": SafeJson(kept)}
        )
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id}
    )

    async def shown(person: Account) -> list[str | None]:
        page = await get_library_agents_by_ids(
            [scene.entry_id, entry.id], person.user_id
        )
        return [_default(item.model_dump(mode="json")) for item in page]

    assert await shown(scene.maker) == [scene.sign_in, None]
    await _give(api, scene)
    assert await shown(scene.member) == [scene.sign_in, None]


async def test_a_default_given_as_a_model_keeps_its_sign_in() -> None:
    asks = AgentGoogleDriveFileInputBlock.Input(
        name=INPUT, value=GoogleDriveFile.model_validate(_file("a-sign-in"))
    )

    default = asks.generate_schema()["default"]

    assert {key: default[key] for key in _file("")} == _file("a-sign-in")


@pytest.mark.parametrize("given", [True, False])
async def test_a_file_in_a_sub_workflow_goes_by_the_same_rule(
    api: httpx.AsyncClient, scene: Scene, given: bool
) -> None:
    if given:
        await _give(api, scene)
    outer_id = await _save(
        api, scene.headers(scene.maker), _running(scene.graph_id, {})
    )

    async def files(person: Account) -> list[Any]:
        read = await graph_db.get_graph(
            outer_id,
            None,
            person.user_id,
            organization_id=scene.org_id,
            team_id=scene.team_id,
            include_subgraphs=True,
        )
        versions = await graph_db.get_graph_all_versions(
            outer_id,
            person.user_id,
            organization_id=scene.org_id,
            team_id=scene.team_id,
            include_subgraphs=True,
        )
        assert read is not None
        return [
            node.input_default.get("value", node.input_default.get("spreadsheet"))
            for graph in (read, *versions)
            for sub_graph in graph.sub_graphs
            for node in sub_graph.nodes
        ]

    assert await files(scene.maker) == [_file(scene.sign_in)] * 4
    shown = _file(scene.sign_in) if given else None
    assert await files(scene.member) == [shown] * 4


# --------------------------------------------------------------------- helpers

READS = (
    "workflow",
    "step",
    "versions",
    "library",
    "library by workflow",
    "library batch",
    "library as Otto lists it",
)


async def _seen(
    api: httpx.AsyncClient, scene: Scene, person: Account
) -> dict[str, str | None]:
    """With which sign-in *person* sees the file picked, in each read of `READS`."""

    async def get(path: str, **params: Any) -> Any:
        answer = await api.get(path, params=params, headers=scene.headers(person))
        assert answer.status_code == 200, answer.text
        return answer.json()

    library, graph_id = "/api/library/agents", scene.graph_id
    workflow = await get(f"/api/graphs/{graph_id}")
    [step] = [
        node["input_default"]["spreadsheet"]
        for node in workflow["nodes"]
        if "spreadsheet" in node["input_default"]
    ]
    [version] = await get(f"/api/graphs/{graph_id}/versions")
    otto = await library_db.list_library_agents(
        person.user_id,
        organization_id=scene.org_id,
        team_id_restriction=scene.team_id,
        include_nodes=True,
    )
    [batch] = await get(f"{library}/batch", ids=[scene.entry_id])
    return {
        "workflow": _default(workflow),
        "step": step and step["_credentials_id"],
        "versions": _default(version),
        "library": _default(await get(f"{library}/{scene.entry_id}")),
        "library by workflow": _default(await get(f"{library}/by-graph/{graph_id}")),
        "library batch": _default(batch),
        "library as Otto lists it": _default(otto.agents[0].model_dump(mode="json")),
    }


def _default(shown: dict[str, Any]) -> str | None:
    """The sign-in of the file it shows as the input's default."""
    file = shown["input_schema"]["properties"][INPUT].get("default")
    return file and file["_credentials_id"]


async def _opened(
    api: httpx.AsyncClient, scene: Scene, person: Account, version: int = 1
) -> dict[str, Any]:
    read = await api.get(
        f"/api/graphs/{scene.graph_id}/versions/{version}",
        headers=scene.headers(person),
    )
    assert read.status_code == 200, read.text
    return read.json()


async def _saves(
    api: httpx.AsyncClient, scene: Scene, workflow: dict[str, Any], way: str
) -> None:
    """The member saves it as the next version."""
    if way == "builder":
        saved = await _member_saves(api, scene, workflow)
        assert saved.status_code == 200, saved.text
    elif way == "API key":
        _, key = await create_api_key(
            name="saves",
            user_id=scene.member.user_id,
            permissions=list(APIKeyPermission),
            organization_id=scene.org_id,
            team_id_restriction=scene.team_id,
        )
        saved = await api.put(
            f"/api/v2/graphs/{scene.graph_id}",
            json=workflow,
            headers={"X-API-Key": key},
        )
        assert saved.status_code == 200, saved.text
    else:
        await library_db.update_graph_in_library(
            graph_db.Graph.model_validate(workflow),
            scene.member.user_id,
            organization_id=scene.org_id,
            team_id=scene.team_id,
        )


async def _member_saves(
    api: httpx.AsyncClient, scene: Scene, workflow: dict[str, Any], version: int = 2
) -> httpx.Response:
    return await api.put(
        f"/api/graphs/{scene.graph_id}",
        json={
            **workflow,
            "id": scene.graph_id,
            "version": version,
            "is_active": False,
        },
        headers=scene.headers(scene.member),
    )


async def _connect_google(person: Account, organization_id: str) -> str:
    sign_in = OAuth2Credentials(
        provider="google",
        title="Drive",
        access_token=SecretStr("token"),
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    manager = IntegrationCredentialsManager().scoped(organization_id)
    await manager.create(person.user_id, sign_in)
    return sign_in.id


def _file(sign_in: str) -> dict[str, str]:
    return {"_credentials_id": sign_in, "id": "file-1", "name": "Plan.xlsx"}


def _workflow(sign_in: str) -> dict[str, Any]:
    """It asks for a file, with one picked as the default, and reads another."""
    asks = graph_db.Node(
        block_id=AgentGoogleDriveFileInputBlock().id,
        input_default={"name": INPUT, "value": _file(sign_in)},
    )
    reads = graph_db.Node(
        block_id=sheets.GoogleSheetsReadBlock().id,
        input_default={"spreadsheet": _file(sign_in), "range": "A1:B2"},
    )
    return graph_db.Graph(
        name="Plan digest", description="", nodes=[asks, reads]
    ).model_dump(mode="json")


def _running(graph_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """It runs *graph_id*, with *inputs* for it."""
    step = graph_db.Node(
        block_id=AgentExecutorBlock().id,
        input_default={
            "user_id": "",
            "graph_id": graph_id,
            "graph_version": 1,
            "inputs": inputs,
            "input_schema": {},
            "output_schema": {},
        },
    )
    return graph_db.Graph(name="Outer", description="", nodes=[step]).model_dump(
        mode="json"
    )


def _only_key(mask: Any) -> str:
    [key] = dict(mask)
    return key


def _handing_on(sign_in: str) -> dict[str, Any]:
    """It asks for a file, with one picked as the default, and hands it to a step."""
    asks = graph_db.Node(
        block_id=AgentGoogleDriveFileInputBlock().id,
        input_default={"name": INPUT, "value": _file(sign_in)},
    )
    reads = graph_db.Node(
        block_id=sheets.GoogleSheetsReadBlock().id, input_default={"range": "A1:B2"}
    )
    link = graph_db.Link(
        source_id=asks.id,
        sink_id=reads.id,
        source_name="result",
        sink_name="spreadsheet",
    )
    return graph_db.Graph(
        name="Plan digest", description="", nodes=[asks, reads], links=[link]
    ).model_dump(mode="json")


async def _save(
    api: httpx.AsyncClient, headers: dict[str, str], workflow: dict[str, Any]
) -> str:
    saved = await api.post(
        "/api/graphs",
        json={"graph": workflow, "source": "builder"},
        headers=headers,
    )
    assert saved.status_code == 200, saved.text
    return saved.json()["id"]


async def _give(
    api: httpx.AsyncClient, scene: Scene, team_id: str | None = None
) -> None:
    """The maker gives the sign-in to *team_id*, the scene's team unless named."""
    team_id = team_id or scene.team_id
    given = await api.post(
        f"/api/integrations/credentials/{scene.sign_in}/give",
        json={"team_id": team_id, "confirm_sign_in": True},
        headers=scene.maker.headers(scene.org_id, team_id),
    )
    assert given.json()["credential"]["team_id"] == team_id, given.text


async def _runs(graph_id: str) -> list[GraphExecution]:
    """The workflow's runs, as each one's starter reads it."""
    rows = await prisma.agentgraphexecution.find_many(where={"agentGraphId": graph_id})
    runs = [await execution_db.get_graph_execution(run.userId, run.id) for run in rows]
    return [run for run in runs if run is not None]


async def _stored(graph_id: str, version: int) -> list[Any]:
    """The files in the steps of a saved version."""
    nodes = await prisma.agentnode.find_many(
        where={"agentGraphId": graph_id, "agentGraphVersion": version}
    )
    values = [dict(node.constantInput) for node in nodes]
    # The input's default first, then the step's.
    values.sort(key=lambda value: "range" in value)
    return [value.get("value", value.get("spreadsheet")) for value in values]


async def _published(publisher: Account, graph_id: str) -> str:
    """Its approved marketplace listing's version, where the workflow is."""
    graph = await prisma.agentgraph.find_first_or_raise(where={"id": graph_id})
    await ensure_profile(publisher.user_id, f"{publisher.user_id}@example.com")
    listing = await prisma.storelisting.create(
        data={
            "slug": f"plan-{graph_id[:8]}",
            "agentGraphId": graph_id,
            "owningUserId": publisher.user_id,
            "owningOrgId": graph.organizationId,
            "hasApprovedVersion": True,
        }
    )
    version = await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "version": 1,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "name": "Plan digest",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            "organizationId": graph.organizationId,
            "teamId": graph.teamId,
        }
    )
    await prisma.storelisting.update(
        where={"id": listing.id}, data={"activeVersionId": version.id}
    )
    return version.id


async def _start(api: httpx.AsyncClient, scene: Scene, graph_id: str, way: str) -> str:
    """The member starts it with no input; what they are told."""
    if way != "schedule":
        answer = await api.post(
            f"/api/graphs/{graph_id}/execute/1",
            json={"inputs": {}, "credentials_inputs": {}, "dry_run": way == "dry run"},
            headers=scene.headers(scene.member),
        )
        return answer.text
    db = MagicMock(
        has_live_resource_access=tenancy.has_live_resource_access,
        increment_onboarding_runs=AsyncMock(),
    )
    skips = MagicMock(note_run_started=AsyncMock(), skip_invalid_run=AsyncMock())
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(scheduler, "get_database_manager_async_client", lambda: db)
        patched.setattr(scheduler, "schedule_skips", skips)
        for asks in ("_paused_for_an_ended_plan", "background_start_refusal"):
            patched.setattr(scheduler, asks, AsyncMock(return_value=None))
        await scheduler._execute_graph(
            schedule_id=str(uuid.uuid4()),
            user_id=scene.member.user_id,
            graph_id=graph_id,
            graph_version=1,
            agent_name="Plan digest",
            cron="0 9 * * 1",
            input_data={},
            input_credentials={},
            organization_id=scene.org_id,
            team_id=scene.team_id,
        )
    return " ".join(str(call.args[1]) for call in skips.skip_invalid_run.mock_calls)
