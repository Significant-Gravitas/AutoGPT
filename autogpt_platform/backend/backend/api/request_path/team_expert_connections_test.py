"""A team's expert uses the connections its team gave it, and nobody's own.

Each person here has GitHub and MCP connections of their own that today's choice
between accounts would prefer to the team's: signed in, with every scope, and
newer, in the company's organization and in their personal one. The team's and the
organization's are plain keys. Every secret is its own marked string.

Every place that reads a connection is asked, as each person, for what the
expert may use. It must answer with what was granted or nothing, and it must never
open a person's store: `opened` counts each time one is.
"""

import asyncio
import hashlib
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CredentialOwnerType, OwnerType, ResourceVisibility
from pydantic import BaseModel, SecretStr

from backend.api.features.experts import team_expert_grants
from backend.api.request_path.conftest import (
    Account,
    Accounts,
    held_exclusively,
    waiting_on,
)
from backend.blocks.mcp.helpers import (
    auto_lookup_mcp_credential,
    invalidate_mcp_credential,
)
from backend.copilot import ai_spans, integration_creds, swap_credentials
from backend.copilot.capabilities.resolve import load_connection_state
from backend.copilot.gate import references
from backend.copilot.tools import ayrshare_managed
from backend.copilot.tools import base as tools_base
from backend.copilot.tools import bash_exec, e2b_sandbox, team_expert_answers
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.bash_exec_test import _make_sandbox
from backend.copilot.tools.connect_integration import ConnectIntegrationTool
from backend.copilot.tools.credential_gaps import CredentialGap
from backend.copilot.tools.e2b_sandbox import SandboxOwner
from backend.copilot.tools.models import (
    BashExecResponse,
    CredentialRejection,
    ErrorResponse,
    SetupInfo,
    SetupRequirementsResponse,
    UserReadiness,
)
from backend.copilot.tools.utils import get_user_credentials
from backend.data import shared_credential_access
from backend.data import user as user_db
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.model import APIKeyCredentials, Credentials, OAuth2Credentials
from backend.data.redis_client import get_redis_async
from backend.executor import manager as executor_manager
from backend.executor import utils as executor_utils
from backend.executor.run_credentials import read_run_credentials
from backend.integrations import creds_manager, expert_connections
from backend.integrations.codex.transport import CodexTransport
from backend.integrations.credential_scope import (
    PersonalConnectionsClosedError,
    TeamExpertActor,
    acting_as,
    acting_only_as,
    acting_team_expert,
    credential_scope,
)
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import (
    team_expert_actor,
)
from backend.integrations.service_identity import UNKNOWN_MCP_SERVICE
from backend.util import cache, e2b_network, feature_flag
from backend.util import service as service_module
from backend.util.exceptions import ExpertNotFoundError
from backend.util.json import SafeJson
from backend.util.service import get_service_client
from backend.util.service_auth import internal_auth_headers
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

SERVER = "https://mcp.example.com/mcp"
SCOPES = frozenset({"repo", "workflow"})
BOX = "box-0123456789abcdef"


class Scene(BaseModel):
    """Squad's admin and member; the organization's owner, who isn't in Squad."""

    owner: Account
    lead: Account
    member: Account
    org_id: str
    general: str
    squad: str
    expert_id: str
    # The team's, the organization's, and another team's.
    github: str
    mcp: str
    org_github: str
    elsewhere: str

    def path(self, rest: str = "") -> str:
        return (
            f"/api/orgs/{self.org_id}/workspaces/{self.squad}"
            f"/experts/{self.expert_id}{rest}"
        )

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.general)

    async def actor(self, person: Account | None = None) -> TeamExpertActor:
        actor = await team_expert_actor((person or self.member).user_id, self.expert_id)
        assert actor is not None
        return actor


@pytest.fixture
def chats_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chats with a team's expert, which the swap asks about."""
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")


class Opened(BaseModel):
    """How many times a person's own store was read or written."""

    times: int = 0


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # A tool call here is about whose connections it reads, not its approval.
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    # People's own GitHub accounts are signed in and never need a refresh.
    signed_in = MagicMock(needs_refresh=MagicMock(return_value=False))
    monkeypatch.setattr(
        creds_manager, "_get_provider_oauth_handler", AsyncMock(return_value=signed_in)
    )
    # What a test cached isn't another's.
    integration_creds._invalidate_all_provider_caches()
    # Nor is what one gave to the box whose id they share.
    monkeypatch.setattr(swap_credentials, "given_to_box", AsyncMock(return_value=set()))


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> Opened:
    count = Opened()
    for name in ("get_user_credentials", "set_user_credentials"):
        real = getattr(user_db, name)

        async def counted(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            count.times += 1
            return await _real(*args, **kwargs)

        monkeypatch.setattr(user_db, name, counted)
    return count


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    owner, lead, member = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    for person in (lead, member):
        await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, member)
    other = await accounts.team(org_id, member)
    for team in (squad, other):
        await prisma.teammember.create(
            data={"teamId": team, "userId": lead.user_id, "isAdmin": True}
        )
    for person in (owner, lead, member):
        for place in (org_id, person.org_id, None):
            manager = IntegrationCredentialsManager().scoped(place)
            for credential in (_signed_in(person), _mcp(f"OWN-{person.user_id}")):
                await manager.create(person.user_id, credential)
    expert = await prisma.expert.create(
        data={
            "name": "Ada",
            "role": "",
            "identity": "You are Ada.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": org_id,
            "teamId": squad,
        }
    )

    async def shared(credential: Credentials, team_id: str | None) -> str:
        added = await shared_credential_access.add_shared_credential(
            credential,
            user_id=lead.user_id if team_id else owner.user_id,
            organization_id=org_id,
            team_id=team_id,
        )
        return added.credentials.id

    try:
        yield Scene(
            owner=owner,
            lead=lead,
            member=member,
            org_id=org_id,
            general=general,
            squad=squad,
            expert_id=expert.id,
            github=await shared(_key("TEAM"), squad),
            mcp=await shared(_mcp("TEAM-MCP", manual=False), squad),
            org_github=await shared(_key("ORG"), None),
            elsewhere=await shared(_key("ELSEWHERE"), other),
        )
    finally:
        await prisma.expert.delete_many(where={"organizationId": org_id})
        await prisma.integrationcredential.delete_many(where={"organizationId": org_id})


@pytest_asyncio.fixture(loop_scope="session")
async def worker(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[list[str]]:
    """This process as a worker is: with no database, it asks the database
    manager over its own routes. The ones it asked are listed."""
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    app = httpx.ASGITransport(app=DatabaseManager().build_fastapi_app())
    asked: list[str] = []

    async def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path.rsplit("/", 1)[-1])
        answered = await app.handle_async_request(request)
        return httpx.Response(
            answered.status_code,
            headers=answered.headers,
            content=await answered.aread(),
        )

    client = get_service_client(DatabaseManagerAsyncClient)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=httpx.MockTransport(answer),
        base_url=inner.base_url,
        headers=internal_auth_headers(),
    )
    monkeypatch.setattr(
        expert_connections,
        "team_expert_connections_db",
        lambda should_retry=True: client,
    )
    monkeypatch.setattr(expert_connections, "experts_db", lambda: client)
    monkeypatch.setattr(integration_creds, "experts_db", lambda: client)
    expert_connections._is_team_expert.cache_clear()
    try:
        yield asked
    finally:
        expert_connections._is_team_expert.cache_clear()
        await inner.aclose()


# ------------------------------------------------------------------ giving


async def test_whoever_manages_the_experts_gives_them_the_teams_connections(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    lead, member = scene.headers(scene.lead), scene.headers(scene.member)
    give = {"credential_id": scene.github}

    refused = await api.post(scene.path("/connections"), json=give, headers=member)
    outside = await api.post(
        scene.path("/connections"), json=give, headers=scene.headers(scene.owner)
    )
    given = await api.post(scene.path("/connections"), json=give, headers=lead)
    again = await api.post(scene.path("/connections"), json=give, headers=lead)
    of_org = await api.post(
        scene.path("/connections"),
        json={"credential_id": scene.org_github},
        headers=lead,
    )

    assert (refused.status_code, outside.status_code) == (403, 403)
    assert given.status_code == 200, given.text
    assert given.json() == again.json()
    assert [
        (c["id"], c["owner"], c["provider"], c["title"])
        for c in of_org.json()["connections"]
    ] == [
        (scene.github, "team", "github", "TEAM"),
        (scene.org_github, "organization", "github", "ORG"),
    ]
    assert "SECRET" not in of_org.text
    # Someone who only looks at the team sees the service, not whose account.
    seen = await api.get(scene.path("/connections"), headers=scene.headers(scene.owner))
    assert [(c["id"], c["title"]) for c in seen.json()["connections"]] == [
        (None, None)
    ] * 2
    listed = await api.get(scene.path(), headers=member)
    assert listed.json()["expert"]["connected_providers"] == ["github"]

    # Nor the host of a server that isn't in the catalog.
    await _grant(scene, scene.mcp)
    known, unknown = [
        next(c for c in answer.json()["connections"] if c["provider"] == "mcp")
        for answer in [
            await api.get(scene.path("/connections"), headers=headers)
            for headers in (member, scene.headers(scene.owner))
        ]
    ]
    assert known["service"] == "mcp:mcp.example.com"
    assert unknown == {
        **dict.fromkeys(("id", "title", "service_name", "service_icon")),
        "provider": "mcp",
        "type": "oauth2",
        "service": UNKNOWN_MCP_SERVICE,
        "owner": "team",
    }
    await prisma.expertcredential.delete_many(
        where={"expertId": scene.expert_id, "credentialId": scene.mcp}
    )

    taken = await api.delete(scene.path(f"/connections/{scene.github}"), headers=lead)
    twice = await api.delete(scene.path(f"/connections/{scene.github}"), headers=lead)
    assert (taken.status_code, twice.status_code) == (204, 404)
    rows = await prisma.auditlog.find_many(
        where={"entityId": scene.expert_id}, order={"createdAt": "asc"}
    )
    assert [(row.action, row.actorUserId) for row in rows] == [
        ("TEAM_EXPERT_CONNECTION_GRANTED", scene.lead.user_id),
        ("TEAM_EXPERT_CONNECTION_GRANTED", scene.lead.user_id),
        ("TEAM_EXPERT_CONNECTION_REVOKED", scene.lead.user_id),
    ]


async def test_only_who_manages_the_experts_takes_a_connection_away(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """A member works with the expert, and the organization's owner may archive
    it, yet neither takes what its team gave it."""
    await _grant(scene, scene.github)
    taking = scene.path(f"/connections/{scene.github}")
    for person in (scene.member, scene.owner):
        refused = await api.delete(taking, headers=scene.headers(person))
        assert refused.status_code == 403, refused.text
        assert await prisma.expertcredential.count(where={"expertId": scene.expert_id})
    taken = await api.delete(taking, headers=scene.headers(scene.lead))
    assert taken.status_code == 204, taken.text


async def test_a_manager_takes_a_connection_back_with_organizations_off(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _grant(scene, scene.github, scene.org_github)
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")

    async def take(person: Account, credential_id: str, **path: str) -> int:
        url = scene.path(f"/connections/{credential_id}")
        for old, new in path.items():
            url = url.replace(getattr(scene, old), new)
        return (await api.delete(url, headers=scene.headers(person))).status_code

    lead = scene.headers(scene.lead)
    give = {"credential_id": scene.mcp}
    given = await api.post(scene.path("/connections"), json=give, headers=lead)
    listed = await api.get(scene.path("/connections"), headers=lead)
    assert (given.status_code, listed.status_code) == (403, 403)

    # Only who has the role, and only in the organization the request is in.
    assert await take(scene.member, scene.github) == 403
    assert await take(scene.owner, scene.github) == 403
    assert await take(scene.lead, scene.github, org_id=scene.lead.org_id) == 403
    assert await take(scene.lead, scene.github) == 204
    left = await prisma.expertcredential.find_many(where={"expertId": scene.expert_id})
    assert [grant.credentialId for grant in left] == [scene.org_github]


async def test_nobodys_own_and_no_other_teams_connection_can_be_given(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    ids = await _own_ids(scene.lead) + [scene.elsewhere, str(uuid.uuid4())]
    for credential_id in ids:
        answer = await api.post(
            scene.path("/connections"),
            json={"credential_id": credential_id},
            headers=scene.headers(scene.lead),
        )
        assert answer.status_code == 404, answer.text
    assert not await prisma.expertcredential.count(where={"expertId": scene.expert_id})


# --------------------------------------------------------- every place that reads


async def _matched(scene: Scene, person: Account) -> object:
    return await get_user_credentials(person.user_id, scene.expert_id)


async def _token(scene: Scene, person: Account) -> object:
    allowed = await integration_creds.expert_allowed_ids(
        person.user_id, scene.expert_id
    )
    return await integration_creds.get_provider_token(
        person.user_id, "github", SCOPES, allowed_ids=allowed
    )


async def _token_unasked(scene: Scene, person: Account) -> object:
    """A caller that forgets the expert's grants."""
    return await integration_creds.get_provider_token(
        person.user_id, "github", SCOPES, allowed_ids=None
    )


async def _placeholders(scene: Scene, person: Account) -> object:
    allowed = await integration_creds.expert_allowed_ids(
        person.user_id, scene.expert_id
    )
    return await integration_creds.placeholder_grants(
        person.user_id, allowed_ids=allowed
    )


async def _shell_keys(scene: Scene, person: Account) -> object:
    allowed = await integration_creds.expert_allowed_ids(
        person.user_id, scene.expert_id
    )
    async with integration_creds.leased_integration_env_vars(
        person.user_id, allowed_ids=allowed
    ) as env:
        return env


async def _mcp_lookup(scene: Scene, person: Account) -> object:
    found = await auto_lookup_mcp_credential(person.user_id, SERVER)
    return found and found.access_token.get_secret_value()


async def _connected(scene: Scene, person: Account) -> object:
    state = await load_connection_state(person.user_id, scene.expert_id)
    # What the person has and the expert wasn't given isn't named either.
    others = state.ungranted.providers if state.ungranted else ()
    return sorted({"github", "mcp"} & set(state.providers)), sorted(others)


async def _run_validates(scene: Scene, person: Account) -> object:
    run = executor_utils._run_credentials(person.user_id, scene.org_id)
    asked = [*(await _shared_ids(scene)), *(await _own_ids(person))]
    return [found for id in asked if (found := await run.get(id))]


async def _node_reads(scene: Scene, person: Account) -> object:
    read = []
    for id in [*(await _shared_ids(scene)), *(await _own_ids(person))]:
        try:
            found, key = await read_run_credentials(
                lambda manager, key, id=id: executor_manager._get_reference(
                    manager, key, id
                ),
                IntegrationCredentialsManager(),
                user_id=person.user_id,
                organization_id=scene.org_id,
                credentials_id=id,
            )
        except ValueError:
            continue
        assert key != person.user_id
        read.append(found)
    return read


async def _leased(scene: Scene, person: Account) -> object:
    leased = []
    manager = expert_connections.turn_connections().scoped(scene.org_id)
    for id in [*(await _shared_ids(scene)), *(await _own_ids(person))]:
        try:
            lease = await manager.acquire_lease(person.user_id, id)
        except ValueError:
            continue
        leased.append(lease.credentials)
        await lease.release()
    return leased


# Each place, and what it finds once GitHub and the MCP server are granted.
Place = Callable[[Scene, Account], Awaitable[object]]
PLACES: dict[str, tuple[Place, Callable[[Scene], object]]] = {
    "matching a block's connection": (_matched, lambda s: ["TEAM", "TEAM-MCP"]),
    "a provider's token": (_token, lambda s: "SECRET-TEAM"),
    "a token, the grants forgotten": (_token_unasked, lambda s: "SECRET-TEAM"),
    "the shell's placeholders": (_placeholders, lambda s: {"github": s.github}),
    "the shell's keys": (_shell_keys, lambda s: {}),
    "an MCP server": (_mcp_lookup, lambda s: "SECRET-TEAM-MCP"),
    "what counts as connected": (_connected, lambda s: (["github", "mcp"], [])),
    "a run's validation": (_run_validates, lambda s: ["TEAM", "TEAM-MCP"]),
    "a step's connection": (_node_reads, lambda s: ["TEAM", "TEAM-MCP"]),
    "a lease": (_leased, lambda s: ["TEAM", "TEAM-MCP"]),
}


@pytest.mark.parametrize("place", PLACES)
async def test_each_place_reads_what_the_expert_was_given_and_no_persons(
    scene: Scene, opened: Opened, place: str
) -> None:
    ask, expected = PLACES[place]
    for person in (scene.lead, scene.member):
        await _own_chat_caches(person, scene)
        before = opened.times
        with _acting(await scene.actor(person), scene):
            nothing = _said(await ask(scene, person))
        assert "OWN" not in repr(nothing) and "TEAM" not in repr(nothing), nothing
        assert opened.times == before

    await _grant(scene, scene.github, scene.mcp)
    # Forged: each names a real connection that isn't theirs to use.
    await _grant(
        scene,
        scene.elsewhere,
        *await _own_ids(scene.lead),
        *await _own_ids(scene.member),
    )

    for person in (scene.lead, scene.member):
        await _own_chat_caches(person, scene)
        before = opened.times
        with _acting(await scene.actor(person), scene):
            found = _said(await ask(scene, person))
        assert found == _said(expected(scene)), place
        assert opened.times == before


@pytest.mark.parametrize("place", PLACES)
async def test_each_place_reads_only_what_a_routine_was_given_of_it(
    scene: Scene, place: str
) -> None:
    await _grant(scene, scene.github, scene.mcp, scene.org_github)
    ask, expected = PLACES[place]
    person, whole = scene.member, await scene.actor()
    await _own_chat_caches(person, scene)
    with _acting(whole.limited_to([scene.github, scene.mcp]), scene):
        assert _said(await ask(scene, person)) == _said(expected(scene))
    with _acting(whole.limited_to([]), scene):
        nothing = repr(_said(await ask(scene, person)))
    for theirs in ("TEAM", "ORG", "OWN", scene.github, scene.org_github):
        assert theirs not in nothing, nothing


async def test_work_inside_other_work_never_has_more_connections(scene: Scene) -> None:
    whole = await scene.actor()
    less = whole.limited_to([scene.github, scene.mcp])
    assert less.limited_to([scene.org_github, scene.mcp]).only_connections == {
        scene.mcp
    }
    assert less.limited_to(None) == less
    with acting_as(less), acting_as(whole):
        assert acting_team_expert() == less
    # A step, say, whose run says itself what it may use.
    with acting_as(less), acting_only_as(whole):
        assert acting_team_expert() == whole


@pytest.mark.parametrize("end", ["revoked", "removed", "moved", "left", "archived"])
async def test_a_connection_is_gone_at_the_next_call_of_a_turn(
    scene: Scene, opened: Opened, end: str
) -> None:
    """The turn began with it, and has used it: nothing it kept outlives it."""
    await _grant(scene, scene.github, scene.mcp)
    person = scene.member
    places = [place for name, place in PLACES.items() if name != "the shell's keys"]
    with _acting(await scene.actor(person), scene):
        for read, expected in places:
            assert _said(await read(scene, person)) == _said(expected(scene))
        await _end(scene, end)

        for read, _expected in places:
            try:
                left = repr(_said(await read(scene, person)))
            except ExpertNotFoundError:
                assert end in ("left", "archived")
                continue
            assert "TEAM" not in left and scene.github not in left, (read, left)
            assert "OWN" not in left
    assert opened.times == 0


@pytest.mark.parametrize("end", ["revoked", "left", "archived"])
@pytest.mark.parametrize("way", ["get", "acquire_lease", "refresh_if_needed", "token"])
async def test_a_connection_that_goes_while_its_owners_side_waits_isnt_handed_out(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, way: str, end: str
) -> None:
    """A refresh, say: the owner's side has it, and the expert no longer does."""
    login = await _teams_login(scene)
    await _grant(scene, login.id)
    person = scene.member.user_id
    waiting, go_on = asyncio.Event(), asyncio.Event()
    owners = IntegrationCredentialsManager().shared(scene.org_id)
    called = "refresh_if_needed" if way == "token" else way
    real = getattr(owners, called)

    async def slow(*args: Any, **kwargs: Any) -> Any:
        handed = await real(*args, **kwargs)
        waiting.set()
        await go_on.wait()
        return handed

    monkeypatch.setattr(owners, called, slow)
    monkeypatch.setattr(
        expert_connections.TeamExpertConnections, "_owners", lambda _self: owners
    )

    async def read() -> object:
        if way == "token":
            return await integration_creds.get_provider_token(
                person, "github", allowed_ids=frozenset({login.id})
            )
        manager = expert_connections.turn_connections()
        if way == "refresh_if_needed":
            return await manager.refresh_if_needed(person, login)
        if way == "acquire_lease":
            return await manager.acquire_lease(person, login.id)
        return await manager.get(person, login.id)

    with _acting(await scene.actor(), scene):
        reading = asyncio.create_task(read())
    try:
        async with asyncio.timeout(30):
            await waiting.wait()
        await _end(scene, end)
        go_on.set()
        async with asyncio.timeout(30):
            [got] = await asyncio.gather(reading, return_exceptions=True)
    finally:
        await cancel_left_running(reading)

    assert got is None or isinstance(got, (ValueError, ExpertNotFoundError)), got
    # Nor does a lease nobody got go on holding it.
    held = (
        await IntegrationCredentialsManager()
        .shared(scene.org_id)
        .acquire_lease(f"team:{scene.squad}", login.id)
    )
    await held.release()


async def test_a_refreshed_login_and_a_lost_one_are_seen_at_once(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The team's changes are announced for the team, not for whoever chats."""
    login = await _teams_login(scene)
    await _grant(scene, login.id, scene.github)
    person, both = scene.member.user_id, frozenset({login.id, scene.github})
    ask = integration_creds.get_provider_token, integration_creds.placeholder_grants
    token, grants = ask
    with _acting(await scene.actor(), scene):
        before = await token(person, "github", allowed_ids=both)
        # Somebody else's run refreshes it.
        with monkeypatch.context() as patched:
            new = login.model_copy(update={"access_token": SecretStr("SECRET-NEW")})
            due = MagicMock(
                needs_refresh=MagicMock(return_value=True),
                refresh_tokens=AsyncMock(return_value=new),
            )
            patched.setattr(
                creds_manager,
                "_get_provider_oauth_handler",
                AsyncMock(return_value=due),
            )
            with acting_only_as(None):
                owners = IntegrationCredentialsManager().shared(scene.org_id)
                await owners.refresh_if_needed(f"team:{scene.squad}", login)
        after = await token(person, "github", allowed_ids=both)
        assert (before, after) == (login.access_token.get_secret_value(), "SECRET-NEW")

        # The shell read what the expert had a moment before one was taken away.
        await prisma.expertcredential.delete_many(where={"credentialId": login.id})
        left = await grants(person, allowed_ids=both)
        assert left["github"] == scene.github


async def test_an_api_key_that_goes_while_a_login_is_refreshed_isnt_the_fallback(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    login = await _teams_login(scene)
    await _grant(scene, login.id, scene.github)

    async def refused(*_args: Any, **_kwargs: Any) -> OAuth2Credentials:
        await _end(scene, "revoked")
        raise ValueError("The provider refused")

    monkeypatch.setattr(
        expert_connections.TeamExpertConnections, "refresh_if_needed", refused
    )
    with _acting(await scene.actor(), scene):
        assert not await integration_creds.get_provider_token(
            scene.member.user_id,
            "github",
            allowed_ids=frozenset({login.id, scene.github}),
        )


def test_every_way_to_get_a_connection_is_looked_at() -> None:
    """A new method of the manager says here what a team's expert gets from it."""
    checked_after_the_wait = {"get", "acquire_lease", "refresh_if_needed"}
    refused = {"cached_getter", "create", "update", "delete", "shared"}
    # What the ones above are made of, for the platform's keys; the store refuses
    # a change; and what no turn or run calls.
    inside = {"acquire", "exists", "scoped", "locks", "release_all_locks"}
    changes = {
        "delete_acquired",
        "locked_provider_credentials",
        "update_acquired",
        "upsert_single_provider",
        "upsert_single_provider_locked",
    }
    outside_a_turn = {"refresh_idle_credentials", "refresh_idle_shared_credentials"}
    methods = {
        name
        for name, value in vars(IntegrationCredentialsManager).items()
        if callable(value) and not name.startswith("_")
    }
    assert methods == (
        checked_after_the_wait | refused | inside | changes | outside_a_turn
    )
    own = vars(expert_connections.TeamExpertConnections)
    assert checked_after_the_wait | refused <= own.keys()


async def test_a_grant_taken_while_a_lease_waits_gives_nothing(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _grant(scene, scene.github)
    owners = IntegrationCredentialsManager().shared(scene.org_id)
    # Its owners' store is asked for the lease only once the grant was found.
    found = asyncio.Event()
    theirs = expert_connections.TeamExpertConnections._owners

    def asked(self: expert_connections.TeamExpertConnections) -> Any:
        found.set()
        return theirs(self)

    monkeypatch.setattr(expert_connections.TeamExpertConnections, "_owners", asked)
    held = await owners.acquire_lease(f"team:{scene.squad}", scene.github)
    waiting: asyncio.Task[Any] | None = None
    try:
        with _acting(await scene.actor(), scene):
            waiting = asyncio.create_task(
                expert_connections.turn_connections().acquire_lease(
                    scene.member.user_id, scene.github
                )
            )
        async with asyncio.timeout(30):
            await found.wait()
        await _end(scene, "revoked")
        assert not waiting.done()
        await held.release()
        with pytest.raises(ValueError, match="not found"):
            async with asyncio.timeout(30):
                await waiting
    finally:
        await held.release()
        if waiting is not None:
            await cancel_left_running(waiting)


@pytest.mark.parametrize("way", ["acquire_lease", "get"])
async def test_a_connection_given_a_moment_late_isnt_leased_as_the_persons(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """Given between the look for its owner and the next: nothing this time, and
    from then on under its owner's lock."""
    real = expert_connections.TeamExpertConnections.granted

    async def late(self: Any, credentials_id: str) -> Any:
        found = await real(self, credentials_id)
        if found is None:
            await _grant(scene, credentials_id)
        return found

    monkeypatch.setattr(expert_connections.TeamExpertConnections, "granted", late)
    person = scene.member.user_id
    with _acting(await scene.actor(), scene):
        theirs = expert_connections.turn_connections()
        if way == "get":
            assert await theirs.get(person, scene.github) is None
            assert await theirs.get(person, scene.github)
            return
        with pytest.raises(ValueError, match="not found"):
            await theirs.acquire_lease(person, scene.github)
        lease = await theirs.acquire_lease(person, scene.github)
        await lease.release()


async def test_a_worker_reads_the_same_through_the_database_manager(
    scene: Scene, opened: Opened, worker: list[str]
) -> None:
    person = scene.member
    await _grant(scene, scene.github, scene.mcp, scene.elsewhere)
    await _grant(scene, *await _own_ids(person))
    before = opened.times

    actor = await scene.actor()
    with pytest.raises(ExpertNotFoundError):
        await scene.actor(scene.owner)
    with _acting(actor, scene):
        theirs = expert_connections.turn_connections()
        listed = await theirs.store.get_all_creds(person.user_id)
        token = await _token(scene, person)
        found = await auto_lookup_mcp_credential(person.user_id, SERVER)
        lease = await theirs.acquire_lease(person.user_id, scene.github)
        await lease.release()
        for id in (scene.elsewhere, *await _own_ids(person, scene.org_id)):
            with pytest.raises(ValueError, match="not found"):
                await theirs.acquire_lease(person.user_id, id)

    assert (_said(listed), token) == (["TEAM", "TEAM-MCP"], "SECRET-TEAM")
    assert found and found.access_token.get_secret_value() == "SECRET-TEAM-MCP"
    assert lease.credentials.title == "TEAM"
    assert {
        "is_team_expert",
        "team_expert_actor",
        "list_team_expert_connections",
        "get_team_expert_connection",
        "team_expert_connection_ids",
    } <= set(worker)
    assert opened.times == before


# ------------------------------------------------------- the store stays closed


async def test_a_persons_store_refuses_while_a_teams_expert_acts(
    scene: Scene, opened: Opened
) -> None:
    person, [own, *_] = scene.member, await _own_ids(scene.member, scene.org_id)
    manager = IntegrationCredentialsManager()
    before = opened.times
    calls: dict[str, Callable[[], Awaitable[object]]] = {
        "list": lambda: manager.store.get_all_creds(person.user_id),
        "one": lambda: manager.get(person.user_id, own),
        "another scope": lambda: manager.scoped(None).get(person.user_id, own),
        "lease": lambda: manager.acquire_lease(person.user_id, own),
        "add": lambda: manager.create(person.user_id, _key("NEW")),
        "delete": lambda: manager.delete(person.user_id, own),
        "a sign-in to a model": lambda: CodexTransport().acquire_runtime_lease(
            person.user_id, own, lock_timeout_seconds=5
        ),
        "sign-ins": lambda: manager.store.get_user_integrations(person.user_id),
    }
    with _acting(await scene.actor(), scene):
        for name, call in calls.items():
            with pytest.raises(PersonalConnectionsClosedError):
                await call()
                pytest.fail(name)
        # Nothing a turn enters inside opens it again.
        with credential_scope(person.org_id), acting_as(None):
            with pytest.raises(PersonalConnectionsClosedError):
                await manager.store.get_all_creds(person.user_id)
        theirs = expert_connections.turn_connections()
        with pytest.raises(PersonalConnectionsClosedError):
            theirs.scoped(person.org_id)
        with pytest.raises(PersonalConnectionsClosedError):
            theirs.shared(scene.org_id)
        with pytest.raises(PersonalConnectionsClosedError):
            await theirs.delete(person.user_id, scene.github)
    assert opened.times == before
    # And the person's own work is as it was.
    assert await manager.scoped(scene.org_id).get(person.user_id, own) is not None


async def test_a_teams_expert_answers_only_whoever_started_its_work(
    scene: Scene, opened: Opened
) -> None:
    await _grant(scene, scene.github)
    before, other = opened.times, scene.lead.user_id
    with _acting(await scene.actor(), scene):
        theirs = expert_connections.turn_connections()
        for ask in (
            lambda: theirs.store.get_all_creds(other),
            lambda: theirs.store.get_creds_by_id(other, scene.github),
            lambda: theirs.get(other, scene.github),
            lambda: theirs.acquire_lease(other, scene.github),
            lambda: theirs.refresh_if_needed(other, _signed_in(scene.lead)),
        ):
            with pytest.raises(PersonalConnectionsClosedError):
                await ask()
    assert opened.times == before


async def test_work_of_its_own_never_takes_the_expert_it_was_started_from(
    scene: Scene,
) -> None:
    """A step and a swap lookup for nobody's expert, from inside the work of a
    team's: each reads the person's own."""
    person = scene.member
    [own, *_] = await _own_ids(person, scene.org_id)
    record = {
        "owner": "session:chat-1",
        "user_id": person.user_id,
        "organization_id": scene.org_id,
        "swaps": True,
        "sandbox_id": "sb-1",
    }
    with _acting(await scene.actor(), scene):
        assert await _step_runs_as(scene, None) is None
        with (
            patch.object(
                swap_credentials, "credential_record", AsyncMock(return_value=record)
            ),
            patch.object(
                swap_credentials, "granted_to_box", AsyncMock(return_value={own})
            ),
        ):
            found = await swap_credentials.resolve_swap_credential(
                person.user_id, "github", "api.github.com", BOX
            )
        assert acting_team_expert() is not None
    assert found and found.values == {own: f"SECRET-OWN-{person.user_id}"}


async def test_only_someone_in_the_team_starts_work_with_its_expert(
    scene: Scene, accounts: Accounts
) -> None:
    stranger = await accounts.personal()
    for person in (scene.owner, stranger):
        with pytest.raises(ExpertNotFoundError):
            await team_expert_actor(person.user_id, scene.expert_id)
    assert (await scene.actor(scene.lead)).team_id == scene.squad

    mine = await _own_expert(scene)
    assert await team_expert_actor(scene.member.user_id, mine) is None
    assert await team_expert_actor(scene.member.user_id, None) is None


class _Probe(BaseTool):
    """A tool that says as whom it runs, and goes to the person's store."""

    def __init__(self) -> None:
        self.seen: list[TeamExpertActor | None] = []

    @property
    def name(self) -> str:
        # One that a team's expert may call.
        return "web_search"

    @property
    def description(self) -> str:
        return ""

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def _execute(self, user_id: str | None, session: Any, **kwargs: Any) -> Any:
        self.seen.append(acting_team_expert())
        try:
            await IntegrationCredentialsManager().store.get_all_creds(user_id or "")
            message = "opened"
        except PersonalConnectionsClosedError:
            message = "closed"
        return ErrorResponse(message=message, session_id=session.session_id)


async def test_a_tool_and_a_step_run_as_the_teams_expert(scene: Scene) -> None:
    session = make_session(
        scene.member.user_id,
        expert_id=scene.expert_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    probe = _Probe()
    answered = await probe.execute(scene.member.user_id, session, "call-1")
    assert "closed" in str(answered.output)
    assert probe.seen == [await scene.actor()]
    assert await _step_runs_as(scene, scene.expert_id) == await scene.actor()
    less = (await scene.actor()).limited_to([scene.github])
    assert await _step_runs_as(scene, scene.expert_id, [scene.github]) == less


@pytest.mark.parametrize("gone", ["archived", "deleted"])
async def test_a_persons_expert_that_is_gone_works_as_it_did(
    scene: Scene, gone: str
) -> None:
    """A chat or a run still names it: calls and steps go on as the person's, and
    only what the expert itself was given can't be found."""
    person = scene.member
    mine = await _own_expert(scene)
    if gone == "archived":
        await prisma.expert.update(where={"id": mine}, data={"isArchived": True})
    else:
        await prisma.expert.delete(where={"id": mine})
    session = make_session(
        person.user_id,
        expert_id=mine,
        organization_id=scene.org_id,
        team_id=scene.general,
    )
    probe = _Probe()
    answered = await probe.execute(person.user_id, session, "call-1")
    assert "opened" in str(answered.output)
    assert probe.seen == [None]
    assert await _step_runs_as(scene, mine) is None
    if gone == "deleted":
        with pytest.raises(ExpertNotFoundError):
            await integration_creds.expert_allowed_ids(person.user_id, mine)


async def test_a_call_that_may_not_run_as_the_expert_is_answered(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the call's own span, as any failed call: the turn goes on."""
    session = make_session(
        scene.member.user_id,
        expert_id=scene.expert_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    sent = MagicMock()
    monkeypatch.setattr(ai_spans, "turn_trace_id", lambda: "turn-1")
    monkeypatch.setattr(ai_spans, "_send_span", sent)
    probe = _Probe()
    await prisma.expert.update(where={"id": scene.expert_id}, data={"isArchived": True})
    refused = await probe.execute(scene.member.user_id, session, "call-1")
    monkeypatch.setattr(
        tools_base,
        "team_expert_actor",
        AsyncMock(side_effect=httpx.ConnectError("gone")),
    )
    unanswered = await probe.execute(scene.member.user_id, session, "call-2")

    assert (refused.success, unanswered.success) == (False, False)
    assert "expert_unavailable" in str(refused.output)
    assert "could not be checked" in str(unanswered.output)
    ended = [call.kwargs["outcome"] for call in sent.call_args_list]
    assert [(outcome.is_error, outcome.error) for outcome in ended] == [
        (True, "ExpertNotFoundError"),
        (True, "ConnectError"),
    ]
    assert probe.seen == []


async def _own_expert(scene: Scene) -> str:
    mine = await prisma.expert.create(
        data={
            "ownerUserId": scene.member.user_id,
            "organizationId": scene.org_id,
            "teamId": scene.general,
            "name": "Mine",
            "role": "",
            "identity": "x",
        }
    )
    return mine.id


async def _step_runs_as(
    scene: Scene, expert_id: str | None, only: list[str] | None = None
) -> TeamExpertActor | None:
    seen: list[TeamExpertActor | None] = []

    async def step(*_args: Any) -> AsyncIterator[tuple[str, str]]:
        seen.append(acting_team_expert())
        yield "output", "done"

    entry = MagicMock(user_id=scene.member.user_id)
    entry.execution_context.expert_id = expert_id
    entry.execution_context.organization_id = scene.org_id
    entry.execution_context.only_connections = only
    with patch.object(executor_manager, "_execute_node_authorized", step):
        outputs = [
            output
            async for output in executor_manager.execute_node(
                MagicMock(), entry, MagicMock()
            )
        ]
    assert outputs == [("output", "done")]
    [actor] = seen
    return actor


async def test_a_run_is_checked_as_the_teams_expert(scene: Scene) -> None:
    seen: list[TeamExpertActor | None] = []

    async def added(**_kwargs: Any) -> str:
        seen.append(acting_team_expert())
        return "run"

    with patch.object(executor_utils, "_add_graph_execution", added):
        await executor_utils.add_graph_execution(
            "graph", scene.member.user_id, expert_id=scene.expert_id
        )
        with pytest.raises(ExpertNotFoundError):
            await executor_utils.add_graph_execution(
                "graph", scene.owner.user_id, expert_id=scene.expert_id
            )
    assert seen == [await scene.actor()]


# ------------------------------------------------------------------- the shell


@pytest.mark.parametrize("behind_proxy", [False, True], ids=["direct", "proxy"])
async def test_the_shell_never_holds_a_teams_key(
    scene: Scene, opened: Opened, behind_proxy: bool
) -> None:
    """Which it is goes by the expert's box: others can be behind the proxy."""
    await _grant(scene, scene.github)
    sandbox = _make_sandbox(exit_code=4)
    sandbox.sandbox_id = "sb-1"
    before = opened.times
    with (
        _acting(await scene.actor(), scene),
        patch.object(e2b_network, "proxy_address", return_value="proxy:8080"),
        patch.object(bash_exec, "box_pinned", AsyncMock(return_value=behind_proxy)),
        patch.object(bash_exec, "selected_credentials", AsyncMock(return_value={})),
        patch.object(bash_exec, "grant_to_box", AsyncMock()) as to_box,
        patch.object(bash_exec, "keep_sandbox_running", AsyncMock()),
        patch.object(
            bash_exec, "get_github_user_git_identity", AsyncMock(return_value=None)
        ) as identity,
    ):
        ran = await bash_exec.BashExecTool()._execute_on_e2b(
            sandbox,
            "gh repo list",
            10,
            "session",
            scene.member.user_id,
            owner=SandboxOwner(kind="expert", id=scene.expert_id),
        )
    envs = sandbox.commands.run.await_args.kwargs["envs"]
    assert isinstance(ran, BashExecResponse)
    assert "SECRET" not in repr(envs) and opened.times == before
    if behind_proxy:
        assert envs["GH_TOKEN"] == f"hsurr:github:{scene.github}"
        to_box.assert_awaited_once_with("sb-1", {"github": scene.github})
        assert "can't use" not in ran.message
    else:
        assert "GH_TOKEN" not in envs
        to_box.assert_not_awaited()
        identity.assert_not_awaited()
        assert "The shell can't use this expert's connection to GitHub" in ran.message
        assert ".." not in ran.message


def _keep_git_name(
    selection: tuple[str, str | None, str | None, frozenset[str] | None],
    token: str,
    profile: dict[str, str],
) -> None:
    """Cache a profile the way a resolved chat selection leaves it."""
    key = integration_creds._profile_key(selection[0], token)
    integration_creds._gh_identity_cache[key] = profile
    integration_creds._gh_identity_accounts[selection] = key


async def test_a_members_own_git_name_is_not_put_on_the_experts_commits(
    scene: Scene,
) -> None:
    """Each kept from the person's own chat, moments ago."""
    user_id = scene.member.user_id
    with credential_scope(scene.org_id):
        kept = (user_id, integration_creds._scope(), None, None)
        _keep_git_name(kept, "own-token", {"GIT_AUTHOR_NAME": "Own"})
        own = await integration_creds.get_github_user_git_identity(
            user_id, allowed_ids=None
        )
    with _acting(await scene.actor(), scene):
        experts = await integration_creds.get_github_user_git_identity(
            user_id, allowed_ids=None
        )
    assert (own, experts) == ({"GIT_AUTHOR_NAME": "Own"}, None)


async def test_the_teams_git_name_ends_with_its_connection(scene: Scene) -> None:
    user_id = scene.member.user_id
    await _grant(scene, scene.github)

    async def git_name() -> dict[str, str] | None:
        return await integration_creds.get_github_user_git_identity(
            user_id, allowed_ids=frozenset({scene.github})
        )

    with _acting(await scene.actor(), scene):
        kept = (user_id, integration_creds._scope(), None, frozenset({scene.github}))
        _keep_git_name(kept, "team-token", {"GIT_AUTHOR_NAME": "Team"})
        assert await git_name() == {"GIT_AUTHOR_NAME": "Team"}
        await _end(scene, "revoked")
        assert await git_name() is None


async def test_an_archived_expert_comes_back_without_its_connections(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _grant(scene, scene.github)
    archived = await api.delete(scene.path(), headers=scene.headers(scene.lead))
    assert archived.status_code == 204, archived.text
    assert not await prisma.expertcredential.count(where={"expertId": scene.expert_id})


async def test_a_connection_given_while_the_expert_is_archived_goes_with_it(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gift found the expert at work and isn't written yet when somebody
    archives it: the archive waits for it, then takes it away."""
    found, write = asyncio.Event(), asyncio.Event()
    real = team_expert_grants.granted_rows

    async def held(*args: Any) -> Any:
        rows = await real(*args)
        found.set()
        await write.wait()
        return rows

    monkeypatch.setattr(team_expert_grants, "granted_rows", held)
    lead = scene.headers(scene.lead)
    give = {"credential_id": scene.github}
    async with asyncio.timeout(30), asyncio.TaskGroup() as both:
        giving = both.create_task(
            api.post(scene.path("/connections"), json=give, headers=lead)
        )
        await found.wait()
        archiving = both.create_task(api.delete(scene.path(), headers=lead))
        # Fails when either of the two stops taking the team's lock.
        lock = f"team-experts:{scene.squad}"
        assert await waiting_on([lock]) == lock
        write.set()
    assert archiving.result().status_code == 204, archiving.result().text
    # It was given. The answer lists what the expert has, and finds no expert when
    # the archive gets there first.
    assert giving.result().status_code in (200, 404), giving.result().text
    assert await prisma.auditlog.count(
        where={
            "entityId": scene.expert_id,
            "action": "TEAM_EXPERT_CONNECTION_GRANTED",
        }
    )
    assert not await prisma.expertcredential.count(where={"expertId": scene.expert_id})


async def test_a_connection_is_taken_away_only_between_other_changes(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """So one that was given again after an archive and a new hire isn't taken by
    a request that looked before."""
    await _grant(scene, scene.github)
    lock = f"team-experts:{scene.squad}"
    taking = scene.path(f"/connections/{scene.github}")
    lead = scene.headers(scene.lead)
    async with asyncio.timeout(60), asyncio.TaskGroup() as both:
        async with held_exclusively(lock) as commit:
            taken = both.create_task(api.delete(taking, headers=lead))
            assert await waiting_on([lock]) == lock
            await commit()
    assert taken.result().status_code == 204, taken.result().text


@pytest.mark.usefixtures("chats_on")
@pytest.mark.parametrize("box", ["the expert's", "the chat's"])
async def test_the_proxy_swaps_in_the_teams_key_and_no_persons(
    scene: Scene, opened: Opened, box: str
) -> None:
    own = await _own_ids(scene.member)
    before = opened.times
    chat = await _chat(scene, scene.expert_id)
    record = {
        "owner": f"session:{chat}" if "chat" in box else f"expert:{scene.expert_id}",
        "user_id": scene.member.user_id,
        "organization_id": scene.org_id,
        "swaps": True,
        "sandbox_id": "sb-1",
    }

    async def swapped() -> dict[str, str]:
        with (
            patch.object(
                swap_credentials, "credential_record", AsyncMock(return_value=record)
            ),
            # The box was handed the member's own as well.
            patch.object(
                swap_credentials,
                "granted_to_box",
                AsyncMock(return_value={scene.github, *own}),
            ),
        ):
            found = await swap_credentials.resolve_swap_credential(
                scene.member.user_id, "github", "api.github.com", BOX
            )
        return found.values if found else {}

    assert await swapped() == {}
    await _grant(scene, scene.github)
    assert await swapped() == {scene.github: "SECRET-TEAM"}
    await _end(scene, "removed")
    assert await swapped() == {}
    assert opened.times == before


@pytest.mark.parametrize(
    "now",
    [
        "organizations off",
        "approvals off",
        "read without the account",
        "not read",
        "not read in time",
    ],
)
async def test_with_the_chats_off_only_the_teams_swaps_end(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    chats_on: None,
    now: str,
) -> None:
    """A person's own never ask about it: not when it's off, and not when nothing
    can say."""
    # An answer is kept for a moment, however long this test takes.
    monkeypatch.setattr(cache, "time", SimpleNamespace(time=lambda: 1_000_000.0))
    swap_credentials._team_expert_chats_on.cache_clear()
    person = scene.member.user_id
    await _grant(scene, scene.github)
    [own, *_] = await _own_ids(scene.member, scene.org_id)
    monkeypatch.setattr(
        swap_credentials, "granted_to_box", AsyncMock(return_value={scene.github, own})
    )

    async def swapped(owner: SandboxOwner) -> dict[str, str]:
        name = f"{owner.id}-{uuid.uuid4()}"
        box = e2b_network.ProxyCredential(username=name, secret="s")
        with credential_scope(scene.org_id):
            await e2b_network._remember(
                box, owner.egress_owner(person), sandbox_id=f"sb-{name}"
            )
        found = await swap_credentials.resolve_swap_credential(
            person, "github", "api.github.com", name
        )
        return found.values if found else {}

    teams = SandboxOwner(
        kind="session",
        id=await _chat(scene, scene.expert_id),
        teams_expert=scene.expert_id,
    )
    plain = SandboxOwner(kind="session", id=await _chat(scene, None))
    assert await swapped(teams) == {scene.github: "SECRET-TEAM"}

    asked = AsyncMock(wraps=swap_credentials.team_expert_chats_enabled)
    if now == "organizations off":
        monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    elif now == "approvals off":
        monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    elif now == "read without the account":
        monkeypatch.delenv("FORCE_FLAG_COPILOT_AUTO_MODE")
        monkeypatch.setattr(
            feature_flag, "_evaluate_flag_value", AsyncMock(return_value=(True, False))
        )
    elif now == "not read":
        asked = AsyncMock(side_effect=RuntimeError("PostHog is down"))
    else:

        async def never(_: str) -> bool:
            return await asyncio.Event().wait()

        asked = AsyncMock(side_effect=never)
        monkeypatch.setattr(swap_credentials, "_CHATS_ON_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(swap_credentials, "team_expert_chats_enabled", asked)
    # Kept for a moment, then asked again.
    assert await swapped(teams) == {scene.github: "SECRET-TEAM"}
    asked.assert_not_awaited()
    swap_credentials._team_expert_chats_on.cache_clear()

    assert await swapped(plain) == {own: f"SECRET-OWN-{person}"}
    asked.assert_not_awaited()
    for _ in range(2):
        with pytest.raises(swap_credentials.NoLiveBox):
            await swapped(teams)
    asked.assert_awaited_once_with(person)
    # A read that hangs refuses every team's computer until it answers.
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    slow = [each for each in errors if "team expert chats are on took over" in each]
    assert len(slow) == (now == "not read in time")


@pytest.mark.usefixtures("chats_on")
async def test_a_chats_computer_is_cleaned_of_what_its_expert_lost_while_chats_are_on(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the box's real grants and its real list. Once the chats are off nothing is
    answered, so the proxy withholds what it can't clean."""
    monkeypatch.setattr(
        swap_credentials, "given_to_box", integration_creds.given_to_box
    )
    swap_credentials._team_expert_chats_on.cache_clear()
    person, sandbox_id = scene.member.user_id, f"sb-{uuid.uuid4()}"
    box = e2b_network.ProxyCredential(username=uuid.uuid4().hex, secret="s")
    owner = SandboxOwner(
        kind="session",
        id=await _chat(scene, scene.expert_id),
        teams_expert=scene.expert_id,
    )
    await _grant(scene, scene.github, scene.org_github)
    with credential_scope(scene.org_id):
        await e2b_network._remember(
            box, owner.egress_owner(person), sandbox_id=sandbox_id
        )
    for login in (scene.github, scene.org_github):
        await integration_creds.grant_to_box(sandbox_id, {"github": login})

    async def answer() -> swap_credentials.SwapCredential:
        found = await swap_credentials.resolve_swap_credential(
            person, "github", "api.github.com", box.username
        )
        assert found is not None and not found.incomplete
        return found

    before = await answer()
    assert before.values.keys() == {scene.github, scene.org_github}
    assert before.scrub_only == {}

    await prisma.expertcredential.delete_many(where={"credentialId": scene.github})
    since = await answer()
    assert since.values == {scene.org_github: before.values[scene.org_github]}
    assert since.scrub_only == {scene.github: "SECRET-TEAM"}

    # The grants run out after two days, the list after thirty.
    redis = await get_redis_async()
    await redis.delete(integration_creds._grant_key(sandbox_id, "github"))
    later = await answer()
    assert (later.values, later.scrub_only) == ({}, before.values)

    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    swap_credentials._team_expert_chats_on.cache_clear()
    with pytest.raises(swap_credentials.NoLiveBox):
        await answer()


@pytest.mark.usefixtures("chats_on")
@pytest.mark.parametrize("since", ["deleted", "taken by a plain chat"])
async def test_the_proxy_swaps_nothing_for_a_chat_that_is_gone(
    scene: Scene, opened: Opened, since: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its computer isn't the person's own instead. A plain chat's is, also before
    the chat is saved."""
    person = scene.member.user_id
    await _grant(scene, scene.github)
    [own, *_] = await _own_ids(scene.member, scene.org_id)
    monkeypatch.setattr(
        swap_credentials, "granted_to_box", AsyncMock(return_value={scene.github, own})
    )

    async def swapped(owner: SandboxOwner) -> dict[str, str]:
        # One computer for each chat.
        name = f"{owner.id}-{owner.teams_expert}"
        box = e2b_network.ProxyCredential(username=name, secret="s")
        with credential_scope(scene.org_id):
            await e2b_network._remember(
                box, owner.egress_owner(person), sandbox_id=f"sb-{name}"
            )
        found = await swap_credentials.resolve_swap_credential(
            person, "github", "api.github.com", box.username
        )
        return found.values if found else {}

    chat = await _chat(scene, scene.expert_id)
    made_for = SandboxOwner(kind="session", id=chat, teams_expert=scene.expert_id)
    # Asked just before too, as a command running on it does.
    assert await swapped(made_for) == {scene.github: "SECRET-TEAM"}

    await prisma.chatsession.delete(where={"id": chat})
    if since != "deleted":
        await prisma.chatsession.create(
            data={
                "id": chat,
                "userId": person,
                "organizationId": scene.org_id,
                "teamId": scene.squad,
            }
        )
    before = opened.times
    with pytest.raises(swap_credentials.NoLiveBox):
        await swapped(made_for)
    assert opened.times == before

    unsaved = SandboxOwner(kind="session", id=str(uuid.uuid4()))
    assert await swapped(unsaved) == {own: f"SECRET-OWN-{person}"}


@pytest.mark.usefixtures("chats_on")
async def test_a_swap_asks_as_often_for_two_connections_as_for_one(
    scene: Scene, worker: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """And puts in none that went while it looked up another: that one is only
    removed."""
    both = sorted([scene.github, scene.org_github])
    record = {
        "owner": f"expert:{scene.expert_id}",
        "user_id": scene.member.user_id,
        "organization_id": scene.org_id,
        "swaps": True,
        "sandbox_id": "sb-1",
    }
    monkeypatch.setattr(
        swap_credentials, "credential_record", AsyncMock(return_value=record)
    )
    monkeypatch.setattr(
        swap_credentials, "granted_to_box", AsyncMock(return_value=set(both))
    )

    async def answer() -> swap_credentials.SwapCredential:
        found = await swap_credentials.resolve_swap_credential(
            scene.member.user_id, "github", "api.github.com", BOX
        )
        assert found is not None
        return found

    async def swapped() -> set[str]:
        return set((await answer()).values)

    await _grant(scene, scene.github)
    assert await swapped() == {scene.github}
    worker.clear()
    assert await swapped() == {scene.github}
    for_one = list(worker)
    await _grant(scene, scene.org_github)
    worker.clear()
    assert await swapped() == set(both)
    assert worker == for_one

    real = swap_credentials.get_provider_token

    async def waits(*args: Any, **kwargs: Any) -> str | None:
        token = await real(*args, **kwargs)
        if kwargs["credential_id"] == both[1]:
            await prisma.expertcredential.delete_many(
                where={"expertId": scene.expert_id, "credentialId": both[0]}
            )
        return token

    before = (await answer()).values
    monkeypatch.setattr(swap_credentials, "get_provider_token", waits)
    since = await answer()
    assert since.values == {both[1]: before[both[1]]}
    assert since.scrub_only == {both[0]: before[both[0]]}


@pytest.mark.usefixtures("chats_on")
@pytest.mark.parametrize("how", ["taken from the expert", "removed from the team"])
async def test_a_login_the_expert_no_longer_has_is_removed_and_not_put_in(
    scene: Scene, opened: Opened, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The other one it has goes on working, in the same answer."""
    await _grant(scene, scene.github, scene.org_github)
    record = {
        "owner": f"expert:{scene.expert_id}",
        "user_id": scene.member.user_id,
        "organization_id": scene.org_id,
        "swaps": True,
        "sandbox_id": "sb-1",
    }
    given = {scene.github, scene.org_github}
    for name, answer in (("credential_record", record), ("granted_to_box", given)):
        monkeypatch.setattr(swap_credentials, name, AsyncMock(return_value=answer))

    async def swapped() -> swap_credentials.SwapCredential:
        found = await swap_credentials.resolve_swap_credential(
            scene.member.user_id, "github", "api.github.com", BOX
        )
        assert found is not None
        return found

    before = await swapped()
    assert before.values.keys() == given
    assert before.scrub_only == {}
    opened_before = opened.times

    if how == "taken from the expert":
        await prisma.expertcredential.delete_many(where={"credentialId": scene.github})
    else:
        await shared_credential_access.remove_shared_credential(
            scene.github, user_id=scene.lead.user_id, organization_id=scene.org_id
        )

    since = await swapped()
    assert since.values == {scene.org_github: before.values[scene.org_github]}
    assert since.scrub_only == {scene.github: "SECRET-TEAM"}
    assert not since.incomplete
    assert opened.times == opened_before


@pytest.mark.usefixtures("chats_on")
async def test_a_login_whose_grant_ran_out_is_removed_and_not_put_in(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The expert still has both, and both work. The box was given one of them too
    long ago to go on using it, and that one is still on its list."""
    await _grant(scene, scene.github, scene.org_github)
    record = {
        "owner": f"expert:{scene.expert_id}",
        "user_id": scene.member.user_id,
        "organization_id": scene.org_id,
        "swaps": True,
        "sandbox_id": "sb-1",
    }
    for name, answer in (
        ("credential_record", record),
        ("granted_to_box", {scene.org_github}),
        ("given_to_box", {scene.github, scene.org_github}),
    ):
        monkeypatch.setattr(swap_credentials, name, AsyncMock(return_value=answer))

    found = await swap_credentials.resolve_swap_credential(
        scene.member.user_id, "github", "api.github.com", BOX
    )

    assert found is not None
    assert found.values.keys() == {scene.org_github}
    assert found.scrub_only == {scene.github: "SECRET-TEAM"}
    assert not found.incomplete


@pytest.mark.usefixtures("chats_on")
async def test_a_teams_login_that_cant_be_refreshed_is_named_beside_its_key(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The box may have used it before."""
    login = await _teams_login(scene)
    await _grant(scene, login.id, scene.github)
    record = {
        "owner": f"expert:{scene.expert_id}",
        "user_id": scene.member.user_id,
        "organization_id": scene.org_id,
        "swaps": True,
        "sandbox_id": "sb-1",
    }
    given = {login.id, scene.github}
    for name, answer in (("credential_record", record), ("granted_to_box", given)):
        monkeypatch.setattr(swap_credentials, name, AsyncMock(return_value=answer))
    due = MagicMock(
        needs_refresh=MagicMock(return_value=True),
        refresh_tokens=AsyncMock(side_effect=ConnectionError()),
    )
    monkeypatch.setattr(
        creds_manager, "_get_provider_oauth_handler", AsyncMock(return_value=due)
    )

    found = await swap_credentials.resolve_swap_credential(
        scene.member.user_id, "github", "api.github.com", BOX
    )

    assert found is not None
    assert found.values == {scene.github: "SECRET-TEAM"}
    assert found.scrub_only == {login.id: login.access_token.get_secret_value()}
    assert not found.incomplete


# ------------------------------------------------------------ what people read


async def test_a_new_box_for_the_chat_starts_with_the_teams_keys_only(
    scene: Scene, opened: Opened
) -> None:
    """As the page opens it, outside any turn."""
    await _grant(scene, scene.github)
    before, person = opened.times, scene.member.user_id
    with_team = await _chat(scene, scene.expert_id)
    with_otto = await _chat(scene, None)

    async def starts_with(chat: str) -> set[str]:
        owner = SandboxOwner.for_session(chat, None).egress_owner(person)
        with credential_scope(scene.org_id):
            grants = await e2b_sandbox._placeholder_grants(owner, address, chat)
            return set(grants.values())

    # Nothing in a box that isn't behind the proxy, whoever else's is.
    address = None
    assert await starts_with(with_team) == set()
    address = "proxy:1080"
    assert await starts_with(with_team) == {scene.github}
    assert opened.times == before
    own = await starts_with(with_otto)
    assert own and own <= set(await _own_ids(scene.member))


async def test_the_page_shows_the_chats_own_computer_with_no_volume(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page's routes run outside any turn, so nothing there says who acts."""
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")

    async def computer(chat: str) -> tuple[str, str, dict[str, str]]:
        answer = await api.get(
            f"/api/chat/sessions/{chat}/computer",
            headers=scene.member.headers(scene.org_id, scene.squad),
        )
        assert answer.status_code == 200, answer.text
        found = answer.json()
        return found["owner_kind"], found["owner_id"], found["mounts"]

    with_team = await _chat(scene, scene.expert_id)
    with_otto = await _chat(scene, None)
    assert await computer(with_team) == ("session", with_team, {})
    kind, owner, mounts = await computer(with_otto)
    assert (kind, owner, len(mounts)) == ("session", with_otto, 1)


async def test_an_approval_card_names_the_teams_connection(scene: Scene) -> None:
    await _grant(scene, scene.github, scene.org_github)
    session = make_session(
        scene.member.user_id,
        expert_id=scene.expert_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    call = references._Call(user_id=scene.member.user_id, session=session, args={})

    # Named outside the turn too, as when the card is drawn again.
    teams = await references._credential(scene.github, call)
    orgs = await references._credential(scene.org_github, call)
    own = [
        await references._credential(id, call) for id in await _own_ids(scene.member)
    ]

    assert teams and (teams.kind, teams.name) == ("Team connection", "TEAM")
    assert orgs and (orgs.kind, orgs.name) == ("Organization connection", "ORG")
    assert set(own) == {None}


@pytest.mark.parametrize("box", ["none", "direct", "behind the proxy"])
@pytest.mark.parametrize("granted", [False, True], ids=["not given", "given"])
async def test_a_missing_connection_is_said_plainly_with_no_card(
    scene: Scene, granted: bool, box: str
) -> None:
    if granted:
        await _grant(scene, scene.github)
    session = make_session(
        scene.member.user_id,
        expert_id=scene.expert_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    sandbox = None if box == "none" else MagicMock(sandbox_id="sb-1")
    pinned = AsyncMock(return_value=box == "behind the proxy")
    answers = team_expert_answers
    with (
        patch.object(answers, "get_current_sandbox", return_value=sandbox),
        patch.object(answers, "box_pinned", pinned),
        # What the installation has set counts only for a turn without a box.
        patch.object(answers, "proxy_address", return_value=sandbox and "proxy:8080"),
    ):
        answered = await ConnectIntegrationTool().execute(
            scene.member.user_id, session, "call-1", provider="github"
        )
    said = str(answered.output)
    assert "team_connection_missing" in said and "setup_requirements" not in said
    assert "don't ask the user to connect an account of their own" in said
    expected = (
        "The shell can't use this expert's connection to GitHub"
        if granted and box != "behind the proxy"
        else "This expert has no connection to GitHub"
    )
    assert expected in said


@pytest.mark.parametrize(
    "card, said, unsaid",
    [
        ("lacks a permission", "lacks the permission this needs: repo", "The shell"),
        ("has to be reconnected", "no longer works", "The shell"),
        ("in use", "already uses the team's connection to Notion", "no longer"),
        ("in use, but refused", "no longer works", "already uses"),
        ("picked for a file, and refused", "connection to Google this", "Notion"),
        ("names no service", "connection to the service this needs", "None"),
    ],
)
async def test_a_card_about_the_teams_own_connection_asks_nobody_to_reconnect(
    scene: Scene, card: str, said: str, unsaid: str
) -> None:
    await _grant(scene, scene.github)
    in_use = card.startswith("in use")
    named = not in_use and "picked" not in card
    gap = CredentialGap(
        kind="missing_scopes" if "permission" in card else "reconnect_required",
        credential_id=scene.github,
        missing_scopes=["repo"] if "permission" in card else [],
    )
    missing: dict[str, Any] = {
        "provider_name": "GitHub",
        "credential_gap": gap.model_dump(),
    }
    if card == "names no service":
        missing = {"provider": None}
    shown = SetupRequirementsResponse(
        message="Your account is connected. Use Reconnect to swap accounts.",
        setup_info=SetupInfo(
            agent_id="id",
            agent_name="Notion",
            user_readiness=UserReadiness(
                has_all_credentials=in_use,
                missing_credentials={"github": missing} if named else {},
                ready_to_run=in_use,
            ),
        ),
        rejection=(
            CredentialRejection(provider="google", detail="Refused")
            if "refused" in card
            else None
        ),
    )

    with _acting(await scene.actor(), scene):
        answer = await team_expert_answers.answer_for_team_expert(shown)
    assert isinstance(answer, ErrorResponse)
    assert said in answer.message and unsaid not in answer.message
    assert "swap accounts" not in answer.message
    # A person's own turn, and a card for an input, are left alone.
    assert await team_expert_answers.answer_for_team_expert(shown) is shown
    for_input = shown.model_copy(deep=True)
    for_input.setup_info.user_readiness = UserReadiness(has_all_credentials=True)
    for_input.rejection = None
    with _acting(await scene.actor(), scene):
        kept = await team_expert_answers.answer_for_team_expert(for_input)
    assert kept is for_input


async def test_what_belongs_to_one_person_stays_out_of_a_teams_expert(
    scene: Scene,
) -> None:
    """A posting profile is made for the person, and their files may hold keys.
    A server that refuses the team's connection doesn't remove it either."""
    await _grant(scene, scene.mcp)
    user_id = scene.member.user_id

    with (
        _acting(await scene.actor(), scene),
        patch.object(ayrshare_managed, "provision_profile", AsyncMock()) as made,
    ):
        refused = await ayrshare_managed.ensure_profile(user_id)
        await invalidate_mcp_credential(user_id, scene.mcp)

    assert refused and refused.error == "ayrshare_not_for_team_experts"
    made.assert_not_awaited()
    assert await prisma.integrationcredential.count(
        where={"id": scene.mcp, "status": "active"}
    )


# ---------------------------------------------------------------------- helpers


class _acting:
    """The scope a turn runs in."""

    def __init__(self, actor: TeamExpertActor, scene: Scene) -> None:
        self._scopes = (credential_scope(scene.org_id), acting_as(actor))

    def __enter__(self) -> None:
        for scope in self._scopes:
            scope.__enter__()

    def __exit__(self, *error: Any) -> None:
        for scope in reversed(self._scopes):
            scope.__exit__(*error)


def _said(found: object) -> object:
    """Credentials by their titles, the platform's own keys left out."""
    if isinstance(found, list):
        return (
            sorted(
                c.title for c in found if not is_system_credential(getattr(c, "id", ""))
            )
            if found and not isinstance(found[0], str)
            else found
        )
    return found


async def _own_chat_caches(person: Account, scene: Scene) -> None:
    """The person has just used their own GitHub in a chat with Otto here, so
    this process holds its token."""
    with credential_scope(scene.org_id):
        token = await integration_creds.get_provider_token(
            person.user_id, "github", SCOPES, allowed_ids=None
        )
    assert token == f"SECRET-OWN-{person.user_id}"


async def _chat(scene: Scene, expert_id: str | None) -> str:
    """A chat of the member's, as creating one leaves it."""
    chat = await prisma.chatsession.create(
        data={
            "id": str(uuid.uuid4()),
            "userId": scene.member.user_id,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
            "metadata": SafeJson({"team_expert": expert_id is not None}),
            **({"expertId": expert_id} if expert_id else {}),
        }
    )
    return chat.id


async def _grant(scene: Scene, *credential_ids: str) -> None:
    await prisma.expertcredential.create_many(
        data=[
            {"expertId": scene.expert_id, "credentialId": id, "provider": "github"}
            for id in credential_ids
        ],
        skip_duplicates=True,
    )


async def _teams_login(scene: Scene) -> OAuth2Credentials:
    """The team's GitHub sign-in, which can be refreshed as an API key can't."""
    login = _signed_in(scene.lead).model_copy(
        update={"id": str(uuid.uuid4()), "title": "TEAM-LOGIN"}
    )
    added = await shared_credential_access.add_shared_credential(
        login,
        user_id=scene.lead.user_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    assert isinstance(added.credentials, OAuth2Credentials)
    return added.credentials


async def _end(scene: Scene, how: str) -> None:
    both = {"in": [scene.github, scene.mcp]}
    if how == "revoked":
        await prisma.expertcredential.delete_many(where={"expertId": scene.expert_id})
    elif how == "removed":
        for id in (scene.github, scene.mcp):
            await shared_credential_access.remove_shared_credential(
                id, user_id=scene.lead.user_id, organization_id=scene.org_id
            )
    elif how == "moved":
        # To another team: nothing in the app does this today.
        other = await prisma.integrationcredential.find_unique_or_raise(
            where={"id": scene.elsewhere}
        )
        await prisma.integrationcredential.update_many(
            where={"id": both, "ownerType": CredentialOwnerType.TEAM},
            data={"ownerId": other.ownerId, "teamId": other.teamId},
        )
    elif how == "left":
        await prisma.teammember.delete_many(
            where={"teamId": scene.squad, "userId": scene.member.user_id}
        )
    else:
        await prisma.expert.update(
            where={"id": scene.expert_id}, data={"isArchived": True}
        )


async def _shared_ids(scene: Scene) -> list[str]:
    return [scene.github, scene.mcp, scene.org_github, scene.elsewhere]


async def _own_ids(person: Account, organization_id: str | None = None) -> list[str]:
    rows = await prisma.integrationcredential.find_many(
        where={"ownerType": CredentialOwnerType.USER, "ownerId": person.user_id},
        order=[{"provider": "asc"}, {"id": "asc"}],
    )
    assert len(rows) == 6
    return [row.id for row in rows if organization_id in (None, row.organizationId)]


def _key(name: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="github", title=name, api_key=SecretStr(f"SECRET-{name}")
    )


def _signed_in(person: Account) -> OAuth2Credentials:
    return OAuth2Credentials(
        provider="github",
        title=f"OWN-{person.user_id}",
        access_token=SecretStr(f"SECRET-OWN-{person.user_id}"),
        scopes=sorted(SCOPES),
    )


def _mcp(name: str, manual: bool = True) -> OAuth2Credentials:
    return OAuth2Credentials(
        provider="mcp",
        title=name,
        access_token=SecretStr(f"SECRET-{name}"),
        access_token_expires_at=int(time.time()) + (90_000 if manual else 9_000),
        scopes=[],
        metadata={
            "mcp_server_url": SERVER,
            "mcp_token_url": f"{SERVER}/token",
            "note": hashlib.sha256(name.encode()).hexdigest()[:8],
        },
    )
