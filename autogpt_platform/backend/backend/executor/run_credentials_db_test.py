"""A person's own run on a connection their team owns, against the real schema
and services: the run validates and its node reads the team's connection while
its starter may use it, and stops at the next node once they can't. Someone in
another team, or the same person in another organization, gets an unknown
connection."""

import uuid
from unittest.mock import MagicMock

import prisma.models
import pytest
from autogpt_libs.auth.models import RequestContext
from pydantic import SecretStr

from backend.api.features.integrations import shared_credentials_routes as routes
from backend.api.features.orgs import db as orgs_db
from backend.blocks.tavily.search import TavilySearchBlock
from backend.data.model import APIKeyCredentials, CredentialsMetaInput
from backend.data.user import get_or_create_user, set_user_credentials
from backend.executor import manager
from backend.executor.run_credentials import RunCredentials, credentials_source
from backend.executor.utils import (
    CRED_ERR_UNKNOWN_PREFIX,
    _validate_node_input_credentials,
)
from backend.integrations.credential_scope import credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.clients import get_integration_credentials_store
from backend.util.test import SpinTestServer

SECRET = "tvly-team-secret-1234"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_persons_run_reads_their_teams_connection_only_while_they_may(
    server: SpinTestServer,
):
    owner, member, colleague = [await _user() for _ in range(3)]
    org = await orgs_db.create_org("Run keys org", f"run-key-{_hex()}", owner)
    elsewhere = await orgs_db.create_org("Other run org", f"run-else-{_hex()}", member)
    for user_id in (member, colleague):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, member)
    await _team(org.id, colleague)
    await _make_team_admin(team, member)
    key = _key()
    await set_user_credentials(member, [key], org.id)
    await routes.give_credential(
        _ctx(member, org.id, team), key.id, routes.GiveCredentialRequest(team_id=team)
    )
    creds_manager = IntegrationCredentialsManager()

    # The giver's own run validates against the team's connection, and its
    # node reads it through the team's store.
    assert await _validation_errors(member, org.id, key.id) == {}
    with credential_scope(org.id):
        source, source_key = await credentials_source(
            creds_manager, member, org.id, key.id
        )
        credentials, lease = await manager._get_node_credentials(
            source, source_key, _meta(key)
        )
    assert source_key == f"team:{team}"
    assert credentials.api_key.get_secret_value() == SECRET
    assert lease is None

    # Someone in another of the organization's teams can't, nor can the giver
    # in another organization.
    for user_id, organization_id in ((colleague, org.id), (member, elsewhere.id)):
        assert await _validation_errors(user_id, organization_id, key.id) == {
            "node-0": {"credentials": f"{CRED_ERR_UNKNOWN_PREFIX}{key.id}"}
        }
        with credential_scope(organization_id):
            assert await credentials_source(
                creds_manager, user_id, organization_id, key.id
            ) == (creds_manager, user_id)

    # Once the giver leaves the team, the next node can't read it either.
    await prisma.models.TeamMember.prisma().delete_many(
        where={"teamId": team, "userId": member}
    )
    assert await _validation_errors(member, org.id, key.id) == {
        "node-0": {"credentials": f"{CRED_ERR_UNKNOWN_PREFIX}{key.id}"}
    }
    with credential_scope(org.id):
        source, source_key = await credentials_source(
            creds_manager, member, org.id, key.id
        )
        with pytest.raises(ValueError):
            await manager._get_node_credentials(source, source_key, _meta(key))
    assert source_key == member


@pytest.mark.asyncio(loop_scope="session")
async def test_a_connection_given_away_mid_run_is_never_read_from_a_stale_copy(
    server: SpinTestServer,
):
    """The node found the connection in its starter's own store; it's given to
    the team before the node reads it, so the read finds nothing rather than
    the copy the person no longer owns."""
    owner, member = await _user(), await _user()
    org = await orgs_db.create_org("Stale keys org", f"stale-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, member)
    team = await _team(org.id, member)
    await _make_team_admin(team, member)
    key = _key()
    await set_user_credentials(member, [key], org.id)
    creds_manager = IntegrationCredentialsManager()

    with credential_scope(org.id):
        source, source_key = await credentials_source(
            creds_manager, member, org.id, key.id
        )
        await routes.give_credential(
            _ctx(member, org.id, team),
            key.id,
            routes.GiveCredentialRequest(team_id=team),
        )
        with pytest.raises(ValueError):
            await manager._get_node_credentials(source, source_key, _meta(key))
        # The next node reads it as the team's.
        source, source_key = await credentials_source(
            creds_manager, member, org.id, key.id
        )
    assert source_key == f"team:{team}"


async def _validation_errors(
    user_id: str, organization_id: str, credentials_id: str
) -> dict[str, dict[str, str]]:
    with credential_scope(organization_id):
        errors, _ = await _validate_node_input_credentials(
            _graph(credentials_id),
            user_id,
            user_credentials=RunCredentials(
                lambda: get_integration_credentials_store().get_all_creds(user_id),
                user_id,
                organization_id,
            ),
        )
    return dict(errors)


def _graph(credentials_id: str) -> MagicMock:
    node = MagicMock()
    node.id = "node-0"
    node.credentials_optional = False
    node.block = TavilySearchBlock()
    node.input_default = {
        "credentials": {
            "id": credentials_id,
            "provider": "tavily",
            "type": "api_key",
            "title": "Tavily",
        }
    }
    return MagicMock(nodes=[node])


def _meta(key: APIKeyCredentials) -> CredentialsMetaInput:
    return CredentialsMetaInput(id=key.id, provider="tavily", type="api_key")


def _key() -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="tavily", api_key=SecretStr(SECRET), title="Team Tavily key"
    )


def _ctx(user_id: str, organization_id: str, team_id: str | None) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=team_id,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"run-key-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"Run keys team {_hex()}", "orgId": organization_id}
    )
    for member_id in member_ids:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team.id, "userId": member_id}
        )
    return team.id


async def _make_team_admin(team_id: str, user_id: str) -> None:
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team_id, "userId": user_id}, data={"isAdmin": True}
    )


def _hex() -> str:
    return uuid.uuid4().hex[:12]
