"""A team's connections, end to end, against the real schema and services.

A team admin adds an API key for the team. A teammate lists it without its
secret; someone in another team of the organization can't see it; a plain
teammate can neither add nor remove one. The admin is removed from the
organization and their account erased: the key stays the team's. The
organization's owner can't use it from outside the team, and removes it
without joining the team.
"""

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime, timedelta
from time import time
from unittest.mock import AsyncMock, MagicMock

import prisma.models
import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import CredentialOwnerType
from pydantic import SecretStr

from backend.api.features.integrations import shared_credentials_routes as routes
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal, team_db
from backend.data import shared_credential_access as access
from backend.data import tenancy
from backend.data.account_erasure.database import delete_rows
from backend.data.account_erasure.marketplace import delete_marketplace
from backend.data.account_erasure.other_members import clear_other_members
from backend.data.account_erasure.preflight import load_subject
from backend.data.account_erasure.shared_agents import (
    plan_transfer,
    transfer_shared_agents,
)
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.data.shared_credentials import (
    get_near_expiry_shared_oauth_credentials,
    get_owner_credential,
    update_owner_credential,
)
from backend.data.user import (
    get_or_create_user,
    get_user_credentials,
    set_user_credentials,
)
from backend.integrations import creds_manager
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.providers import ProviderName
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import (
    ConflictError,
    InvalidInputError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

SECRET = "sk-team-secret-1234"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teams_connection_outlives_the_admin_who_added_it(
    server: SpinTestServer, mocker
):
    owner, team_admin, teammate, colleague = [await _user() for _ in range(4)]
    org = await orgs_db.create_org("Team keys org", f"team-key-{_hex()}", owner)
    for user_id in (team_admin, teammate, colleague):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, team_admin, teammate)
    other_team = await _team(org.id, colleague)
    await _make_team_admin(team, team_admin)

    added = await _add(team_admin, org.id, team)
    assert (added.owner_type, added.team_id) == ("TEAM", team)

    listed = await routes.list_shared_credentials(
        _ctx(teammate, org.id, team), None, None
    )
    assert [credential.id for credential in listed] == [added.id]
    assert SECRET not in listed[0].model_dump_json()
    fetched = await routes.get_shared_credential(_ctx(teammate, org.id, team), added.id)
    assert fetched.id == added.id

    # Someone in another of the organization's teams doesn't see it.
    with pytest.raises(HTTPException) as missing:
        await routes.get_shared_credential(
            _ctx(colleague, org.id, other_team), added.id
        )
    assert missing.value.status_code == 404
    assert (
        await routes.list_shared_credentials(
            _ctx(colleague, org.id, other_team), team, None
        )
        == []
    )
    # A removal someone may not make never takes the lease its refresh waits
    # on.
    lease = mocker.spy(IntegrationCredentialsManager, "acquire_lease")
    with pytest.raises(NotFoundError):
        await routes.remove_shared_credential(
            _ctx(colleague, org.id, other_team), added.id
        )
    with pytest.raises(NotFoundError):
        await access.remove_shared_credential(
            added.id, user_id=colleague, organization_id=org.id
        )

    # A plain teammate uses it, but can't add or remove one.
    with pytest.raises(NotAuthorizedError):
        await _add(teammate, org.id, team)
    with pytest.raises(NotAuthorizedError):
        await routes.remove_shared_credential(_ctx(teammate, org.id, team), added.id)
    with pytest.raises(NotAuthorizedError):
        await access.remove_shared_credential(
            added.id, user_id=teammate, organization_id=org.id
        )
    lease.assert_not_called()

    # The teammate takes over the team, so its last admin can leave.
    await _make_team_admin(team, teammate)
    await member_removal.remove_org_member(org.id, team_admin, requesting_user_id=owner)
    await _erase(team_admin)

    row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
        where={"id": added.id}
    )
    assert (row.ownerType, row.ownerId, row.teamId, row.status) == (
        CredentialOwnerType.TEAM,
        team,
        team,
        "active",
    )
    listed = await routes.list_shared_credentials(
        _ctx(teammate, org.id, team), None, None
    )
    assert [credential.id for credential in listed] == [added.id]

    # Outside the team, the organization's owner can't use it: no run reads
    # it for them, and it isn't in their list.
    assert await access.get_usable_shared_credential(owner, org.id, added.id) is None
    assert (
        await routes.list_shared_credentials(_ctx(owner, org.id, None), team, None)
        == []
    )
    # They remove it without joining the team, and the audit log names them.
    removed = await routes.remove_shared_credential(_ctx(owner, org.id, None), added.id)
    assert removed.deleted is True
    assert (
        await routes.list_shared_credentials(_ctx(teammate, org.id, team), None, None)
        == []
    )
    audit = await prisma.models.AuditLog.prisma().find_first_or_raise(
        where={"entityId": added.id, "action": "SHARED_CREDENTIAL_REMOVED"}
    )
    assert (audit.actorUserId, audit.teamId) == (owner, team)
    assert audit.afterJson == {
        "ownerType": "TEAM",
        "provider": "openai",
        "removedFromOutsideTheTeam": True,
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_removing_a_sign_in_survives_its_provider_refusing_the_revoke(
    server: SpinTestServer, mocker
):
    owner = await _user()
    org = await orgs_db.create_org("Refused keys org", f"refused-{_hex()}", owner)
    # Stored on Python 3.13, its provider reads "ProviderName.GITHUB".
    sign_in = _sign_in().model_copy(update={"provider": "ProviderName.GITHUB"})
    await set_user_credentials(owner, [sign_in], org.id)
    await routes.give_credential(
        _ctx(owner, org.id, None),
        sign_in.id,
        routes.GiveCredentialRequest(team_id=None, confirm_sign_in=True),
    )
    revoke = mocker.patch.object(
        routes, "revoke_provider_tokens", AsyncMock(side_effect=RuntimeError("down"))
    )

    removed = await routes.remove_shared_credential(
        _ctx(owner, org.id, None), sign_in.id
    )

    # It was asked of the provider by its canonical name, and the failure
    # reads as not revoked, since the grant may still be live.
    revoke.assert_awaited_once()
    assert revoke.await_args.args[0] == ProviderName.GITHUB
    assert (removed.deleted, removed.revoked) == (True, False)
    row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
        where={"id": sign_in.id}
    )
    assert row.status == "revoked"


@pytest.mark.asyncio(loop_scope="session")
async def test_the_organizations_own_connections_are_its_admins_to_manage(
    server: SpinTestServer,
):
    owner, admin, member, billing = [await _user() for _ in range(4)]
    org = await orgs_db.create_org("Org keys org", f"org-key-{_hex()}", owner)
    for user_id in (admin, member, billing):
        await orgs_db.add_org_member(org.id, user_id)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": admin}, data={"isAdmin": True}
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": billing}, data={"isBillingManager": True}
    )

    added = await _add(admin, org.id, None)
    assert (added.owner_type, added.team_id) == ("ORG", None)
    # Every member uses them, a billing manager as much as anyone; only the
    # owner and admins add or remove one.
    for user_id in (member, billing):
        listed = await routes.list_shared_credentials(
            _ctx(user_id, org.id, None), None, None
        )
        assert [credential.id for credential in listed] == [added.id]
        with pytest.raises(NotAuthorizedError):
            await _add(user_id, org.id, None)
        with pytest.raises(NotAuthorizedError):
            await routes.remove_shared_credential(_ctx(user_id, org.id, None), added.id)
    await routes.remove_shared_credential(_ctx(admin, org.id, None), added.id)
    assert (
        await routes.list_shared_credentials(_ctx(member, org.id, None), None, None)
        == []
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_connections_stay_within_their_owners_bounds(
    server: SpinTestServer, mocker
):
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("Bounds org", f"bounds-{_hex()}", owner)
    elsewhere = await orgs_db.create_org("Elsewhere org", f"else-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    foreign_team = await _team(elsewhere.id, owner)
    await _make_team_admin(team, team_admin)

    # The owner's override never reaches another organization's team.
    with pytest.raises(NotFoundError):
        await _add(owner, org.id, foreign_team)
    personal = _api_key()
    await set_user_credentials(owner, [personal], org.id)
    with pytest.raises(NotFoundError):
        await routes.give_credential(
            _ctx(owner, org.id, None),
            personal.id,
            routes.GiveCredentialRequest(team_id=foreign_team),
        )

    # A new connection gets its own id, whatever the request carries.
    copied = _api_key()
    copied.id = personal.id
    added = await routes.add_shared_credential(
        _ctx(team_admin, org.id, team),
        ProviderName.OPENAI,
        routes.AddSharedCredentialRequest(team_id=team, credentials=copied),
    )
    assert added.id != personal.id
    assert (await _owner_of(personal.id))[0] == CredentialOwnerType.USER
    for provider, listed in ((ProviderName.GITHUB, []), (ProviderName.OPENAI, [added])):
        assert [
            credential.id
            for credential in await routes.list_shared_credentials(
                _ctx(team_admin, org.id, team), None, provider
            )
        ] == [credential.id for credential in listed]

    # Removal reaches only this organization's shared connections: not a
    # member's own, nor another organization's, even for the owner of both.
    theirs = _api_key()
    await set_user_credentials(team_admin, [theirs], org.id)
    other_orgs = await _add(owner, elsewhere.id, None)
    for foreign in (theirs.id, other_orgs.id):
        with pytest.raises(NotFoundError):
            await routes.remove_shared_credential(_ctx(owner, org.id, None), foreign)
        with pytest.raises(NotFoundError):
            await access.remove_shared_credential(
                foreign, user_id=owner, organization_id=org.id
            )
        row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
            where={"id": foreign}
        )
        assert row.status == "active"
    assert (await _owner_of(theirs.id))[0] == CredentialOwnerType.USER

    # One that triggers use stays until they're removed.
    await _webhook(team_admin, org.id, added.id)
    with pytest.raises(ConflictError):
        await routes.remove_shared_credential(_ctx(team_admin, org.id, team), added.id)

    # Each one is as bounded in size as a person's own, and no one adds one
    # that claims AutoGPT manages it.
    huge = APIKeyCredentials(provider="openai", api_key=SecretStr("k" * 70_000))
    managed = _api_key()
    managed.is_managed = True
    for refused in (huge, managed):
        with pytest.raises(InvalidInputError):
            await routes.add_shared_credential(
                _ctx(team_admin, org.id, team),
                ProviderName.OPENAI,
                routes.AddSharedCredentialRequest(team_id=team, credentials=refused),
            )
    assert [
        credential.id
        for credential in await routes.list_shared_credentials(
            _ctx(team_admin, org.id, team), None, None
        )
    ] == [added.id]

    # A team or organization holds a bounded number.
    mocker.patch(
        "backend.data.shared_credential_access.MAX_SHARED_CREDENTIALS_PER_OWNER", 1
    )
    with pytest.raises(InvalidInputError):
        await _add(team_admin, org.id, team)
    assert (await _add(owner, org.id, None)).owner_type == "ORG"
    with pytest.raises(InvalidInputError):
        await _add(owner, org.id, None)


@pytest.mark.asyncio(loop_scope="session")
async def test_one_connection_is_read_alone_and_only_under_its_owner(
    server: SpinTestServer,
):
    """A lease or a refresh reads one connection on its own, under the key and
    organization that own it. Another team's key, the organization's own,
    another organization and a removed connection read as absent."""
    owner, admin = await _user(), await _user()
    org = await orgs_db.create_org("One-row org", f"one-row-{_hex()}", owner)
    elsewhere = await orgs_db.create_org("One-row else", f"one-else-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, admin)
    team, other_team = await _team(org.id, admin), await _team(org.id, admin)
    await _make_team_admin(team, admin)
    added = await _add(admin, org.id, team)
    store = IntegrationCredentialsManager().shared(org.id).store

    found = await store.get_creds_by_id(f"team:{team}", added.id)
    assert found is not None
    assert (found.id, found.title) == (added.id, "Team OpenAI key")
    for key, organization_id in (
        (f"team:{other_team}", org.id),
        (f"org:{org.id}", org.id),
        (f"team:{team}", elsewhere.id),
    ):
        assert await get_owner_credential(key, organization_id, added.id) is None

    await access.remove_shared_credential(
        added.id, user_id=admin, organization_id=org.id
    )
    assert await store.get_creds_by_id(f"team:{team}", added.id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_two_adds_for_one_owner_cannot_both_take_its_last_place(
    server: SpinTestServer, mocker
):
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("Room keys org", f"room-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    await _make_team_admin(team, team_admin)
    mocker.patch.object(access, "MAX_SHARED_CREDENTIALS_PER_OWNER", 1)

    # Each add, once it has counted, waits for the other to count too. The
    # owner's lock keeps the second from counting until the first commits,
    # so the wait times out and the second counts the first's connection.
    counted, both_counted = [], asyncio.Event()
    held = access._held

    async def count_then_wait(*args, **kwargs):
        room = await held(*args, **kwargs)
        counted.append(room)
        if len(counted) == 2:
            both_counted.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(both_counted.wait(), timeout=5)
        return room

    mocker.patch.object(access, "_held", count_then_wait)
    results = await asyncio.gather(
        _add(team_admin, org.id, team),
        _add(team_admin, org.id, team),
        return_exceptions=True,
    )

    assert sorted(type(result).__name__ for result in results) == [
        "InvalidInputError",
        "SharedCredentialMeta",
    ]
    assert counted == [0, 1]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("change", ["add", "give"])
async def test_no_connection_outlives_a_team_deleted_mid_change(
    server: SpinTestServer, mocker, change: str
):
    """An add or give that found the team live holds the team's tenancy lock,
    so the team's deletion waits for it, then deletes what it stored."""
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("Gone team org", f"gone-team-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    await _make_team_admin(team, team_admin)
    own = _api_key()
    await set_user_credentials(team_admin, [own], org.id)

    # Once it has found the team live, and before it writes, the change waits
    # for the deletion. The lock keeps the deletion from finishing, so the
    # wait times out. (After the write, the row's key on the team would hold
    # the deletion up anyway.)
    checked, deleted = asyncio.Event(), asyncio.Event()
    require_manager = access._require_manager

    async def check_then_wait(*args, **kwargs):
        owner_type = await require_manager(*args, **kwargs)
        checked.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(deleted.wait(), timeout=5)
        return owner_type

    mocker.patch.object(access, "_require_manager", check_then_wait)
    # The change holds the team's lock for its whole 5 s wait, as long as a
    # change waits for its locks before answering busy: the deletion waits
    # here as long as it needs to (`tenancy.CHANGE_LOCK_TIMEOUT`).
    mocker.patch.object(tenancy, "CHANGE_LOCK_TIMEOUT", timedelta(seconds=30))

    async def delete_the_team():
        await asyncio.wait_for(checked.wait(), timeout=10)
        await team_db.delete_team(team, org_id=org.id, actor_user_id=owner)
        deleted.set()

    changing = (
        _add(team_admin, org.id, team)
        if change == "add"
        else routes.give_credential(
            _ctx(team_admin, org.id, team),
            own.id,
            routes.GiveCredentialRequest(team_id=team),
        )
    )
    await asyncio.wait_for(asyncio.gather(changing, delete_the_team()), timeout=60)

    assert not await prisma.models.IntegrationCredential.prisma().find_many(
        where={"organizationId": org.id, "teamId": team, "status": "active"}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_giving_a_connection_keeps_its_id_for_the_workflows_that_name_it(
    server: SpinTestServer, mocker
):
    notify = mocker.patch.object(routes, "notify_credentials_changed", AsyncMock())
    owner, team_admin, teammate = [await _user() for _ in range(3)]
    org = await orgs_db.create_org("Give keys org", f"give-key-{_hex()}", owner)
    for user_id in (team_admin, teammate):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, team_admin, teammate)
    await _make_team_admin(team, team_admin)
    admin_ctx = _ctx(team_admin, org.id, team)

    key, sign_in, hooked = _api_key(), _sign_in(), _api_key()
    await set_user_credentials(team_admin, [key, sign_in, hooked], org.id)
    # Until it's given, a person's connection is no one else's to read.
    with pytest.raises(HTTPException) as hidden:
        await routes.get_shared_credential(_ctx(teammate, org.id, team), key.id)
    assert hidden.value.status_code == 404
    given = await routes.give_credential(
        admin_ctx, key.id, routes.GiveCredentialRequest(team_id=team)
    )
    assert isinstance(given, routes.CredentialGivenResponse)
    assert (given.credential.id, given.credential.owner_type) == (key.id, "TEAM")
    # Every process drops its cached copy of the person's list.
    notify.assert_awaited_once_with(team_admin, "openai")
    assert await _owner_of(key.id) == (CredentialOwnerType.TEAM, team, team_admin)
    assert {c.id for c in await get_user_credentials(team_admin, org.id)} == {
        sign_in.id,
        hooked.id,
    }
    audit = await prisma.models.AuditLog.prisma().find_first(
        where={"entityId": key.id, "action": "CREDENTIAL_GIVEN_TO_TEAM"}
    )
    assert audit is not None and audit.actorUserId == team_admin
    listed = await routes.list_shared_credentials(
        _ctx(teammate, org.id, team), None, None
    )
    assert [credential.id for credential in listed] == [key.id]

    # A sign-in is given only once its owner confirms.
    asked = await routes.give_credential(
        admin_ctx, sign_in.id, routes.GiveCredentialRequest(team_id=team)
    )
    assert isinstance(asked, routes.CredentialGiveNeedsConfirmationResponse)
    assert (await _owner_of(sign_in.id))[0] == CredentialOwnerType.USER
    confirmed = await routes.give_credential(
        admin_ctx,
        sign_in.id,
        routes.GiveCredentialRequest(team_id=team, confirm_sign_in=True),
    )
    assert isinstance(confirmed, routes.CredentialGivenResponse)

    # One that triggers use stays until they're removed.
    await _webhook(team_admin, org.id, hooked.id)
    with pytest.raises(ConflictError):
        await routes.give_credential(
            admin_ctx, hooked.id, routes.GiveCredentialRequest(team_id=team)
        )
    assert (await _owner_of(hooked.id))[0] == CredentialOwnerType.USER

    # A plain teammate can't give theirs; no one can give someone else's.
    own = _api_key()
    await set_user_credentials(teammate, [own], org.id)
    with pytest.raises(NotAuthorizedError):
        await routes.give_credential(
            _ctx(teammate, org.id, team),
            own.id,
            routes.GiveCredentialRequest(team_id=team),
        )
    with pytest.raises(HTTPException) as missing:
        await routes.give_credential(
            admin_ctx, own.id, routes.GiveCredentialRequest(team_id=team)
        )
    assert missing.value.status_code == 404

    # A personal organization's connections stay its person's.
    personal_org, personal_team = await orgs_db.get_user_default_team(team_admin)
    assert personal_org and personal_team
    mine = _api_key()
    await set_user_credentials(team_admin, [mine], personal_org)
    with pytest.raises(NotAuthorizedError):
        await routes.give_credential(
            _ctx(team_admin, personal_org, personal_team),
            mine.id,
            routes.GiveCredentialRequest(team_id=personal_team),
        )

    # AutoGPT-managed keys and sign-ins tied to their account stay with it,
    # however an older row spells the provider.
    managed = _api_key().model_copy(update={"is_managed": True})
    chatgpt = _sign_in().model_copy(update={"provider": "codex"})
    older_chatgpt = _sign_in().model_copy(update={"provider": "ProviderName.CODEX"})
    runtime = _sign_in().model_copy(update={"refresh_strategy": "provider_runtime"})
    await set_user_credentials(
        team_admin, [hooked, managed, chatgpt, older_chatgpt, runtime], org.id
    )
    for kept in (managed, chatgpt, older_chatgpt, runtime):
        with pytest.raises(NotAuthorizedError):
            await routes.give_credential(
                admin_ctx,
                kept.id,
                routes.GiveCredentialRequest(team_id=team, confirm_sign_in=True),
            )
        assert (await _owner_of(kept.id))[0] == CredentialOwnerType.USER


@pytest.mark.asyncio(loop_scope="session")
async def test_giving_and_replacing_the_persons_list_never_interleave(
    server: SpinTestServer, mocker
):
    """A person's whole-list replace that drops a connection, run while that
    connection is being given, never revokes the row the team now owns."""
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("Race keys org", f"race-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    await _make_team_admin(team, team_admin)
    key, other = _api_key(), _api_key()
    await set_user_credentials(team_admin, [key, other], org.id)

    # Pause the give once it has read the row; the replace then runs. It
    # has to wait for the give's lock, so the pause times out and the give
    # finishes first. Without that lock the replace would revoke the row.
    read, replaced = asyncio.Event(), asyncio.Event()
    require_manager = access._require_manager

    async def paused(*args, **kwargs):
        read.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(replaced.wait(), timeout=5)
        return await require_manager(*args, **kwargs)

    async def replace() -> None:
        await read.wait()
        await set_user_credentials(team_admin, [other], org.id)
        replaced.set()

    mocker.patch.object(access, "_require_manager", paused)
    await asyncio.gather(
        access.give_credential(
            key.id,
            user_id=team_admin,
            organization_id=org.id,
            team_id=team,
            confirm_sign_in=False,
        ),
        replace(),
    )

    row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
        where={"id": key.id}
    )
    assert (row.ownerType, row.status) == (CredentialOwnerType.TEAM, "active")
    assert [c.id for c in await get_user_credentials(team_admin, org.id)] == [other.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_write_of_another_connection_reads_the_list_after_a_give(
    server: SpinTestServer, mocker
):
    """A refresh of one of the person's connections rewrites their whole
    list. Run while another is being given, it must read the list after the
    give, or it writes back a row the team now owns and the refresh is lost."""
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("List keys org", f"list-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    await _make_team_admin(team, team_admin)
    given, refreshed = _api_key(), _api_key()
    await set_user_credentials(team_admin, [given, refreshed], org.id)

    # The give pauses until the writer has read the list; the writer then
    # waits for the give before writing. Holding the person's list lock, the
    # give keeps the writer from reading, its pause times out, and the writer
    # reads the list without the connection it gave.
    giving, listed, given_away = asyncio.Event(), asyncio.Event(), asyncio.Event()
    store = routes.creds_manager.scoped(org.id).store
    read_list = store._get_persisted_user_creds_unlocked
    give = access.give_credential

    async def read_then_wait(user_id: str):
        persisted = await read_list(user_id)
        listed.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(given_away.wait(), timeout=5)
        return persisted

    async def paused_give(*args, **kwargs):
        giving.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(listed.wait(), timeout=5)
        try:
            return await give(*args, **kwargs)
        finally:
            given_away.set()

    async def write_other() -> None:
        await giving.wait()
        await store.update_creds(
            team_admin, refreshed.model_copy(update={"title": "Refreshed key"})
        )

    mocker.patch.object(store, "_get_persisted_user_creds_unlocked", read_then_wait)
    mocker.patch.object(access, "give_credential", paused_give)
    await asyncio.gather(
        routes.give_credential(
            _ctx(team_admin, org.id, team),
            given.id,
            routes.GiveCredentialRequest(team_id=team),
        ),
        write_other(),
    )

    assert (await _owner_of(given.id))[0] == CredentialOwnerType.TEAM
    kept = await get_user_credentials(team_admin, org.id)
    assert [(c.id, c.title) for c in kept] == [(refreshed.id, "Refreshed key")]


@pytest.mark.asyncio(loop_scope="session")
async def test_removing_a_sign_in_mid_refresh_revokes_the_token_stored_last(
    server: SpinTestServer, mocker
):
    """A removal waits for a refresh in flight, so the token it revokes at
    the provider is the new one, not one the refresh already replaced."""
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("Revoke keys org", f"revoke-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    await _make_team_admin(team, team_admin)
    sign_in = _sign_in(idle_days=20)
    await set_user_credentials(team_admin, [sign_in], org.id)
    await routes.give_credential(
        _ctx(team_admin, org.id, team),
        sign_in.id,
        routes.GiveCredentialRequest(team_id=team, confirm_sign_in=True),
    )

    refreshing, proceed = asyncio.Event(), asyncio.Event()
    fresh = sign_in.model_copy(
        update={
            "access_token": SecretStr("fresh-access"),
            "access_token_expires_at": int(time()) + 3_600,
        }
    )

    async def slow_provider(_credentials):
        refreshing.set()
        await asyncio.wait_for(proceed.wait(), timeout=10)
        return fresh

    handler = MagicMock(
        needs_refresh=MagicMock(return_value=True), refresh_tokens=slow_provider
    )
    mocker.patch.object(
        IntegrationCredentialsManager,
        "_get_oauth_handler",
        AsyncMock(return_value=handler),
    )
    revoke = mocker.patch.object(
        routes, "revoke_provider_tokens", AsyncMock(return_value=True)
    )
    # The removal asks for its lease only after reading the connection.
    removing = asyncio.Event()
    acquire_lease = IntegrationCredentialsManager.acquire_lease

    async def lease_when_removing(self, *args, **kwargs):
        removing.set()
        return await acquire_lease(self, *args, **kwargs)

    mocker.patch.object(
        IntegrationCredentialsManager, "acquire_lease", lease_when_removing
    )

    refresh = asyncio.create_task(
        IntegrationCredentialsManager()
        .shared(org.id)
        .refresh_if_needed(f"team:{team}", sign_in)
    )
    await asyncio.wait_for(refreshing.wait(), timeout=10)
    remove = asyncio.create_task(
        routes.remove_shared_credential(_ctx(team_admin, org.id, team), sign_in.id)
    )
    try:
        # The removal has read the old token and waits on the refresh; only
        # then does the provider answer.
        await asyncio.wait_for(removing.wait(), timeout=10)
    finally:
        proceed.set()
        await asyncio.wait_for(asyncio.gather(refresh, remove), timeout=30)

    revoke.assert_awaited_once()
    assert revoke.await_args.args[1].access_token.get_secret_value() == "fresh-access"
    row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
        where={"id": sign_in.id}
    )
    assert row.status == "revoked"
    # Removed by its team's admin, from inside the team.
    audit = await prisma.models.AuditLog.prisma().find_first_or_raise(
        where={"entityId": sign_in.id, "action": "SHARED_CREDENTIAL_REMOVED"}
    )
    assert (audit.actorUserId, audit.afterJson) == (
        team_admin,
        {"ownerType": "TEAM", "provider": "github"},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_idle_team_sign_in_is_refreshed_where_it_is(
    server: SpinTestServer, mocker
):
    owner, team_admin = await _user(), await _user()
    org = await orgs_db.create_org("Refresh keys org", f"refresh-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, team_admin)
    team = await _team(org.id, team_admin)
    archived = await _team(org.id, team_admin)
    await _make_team_admin(team, team_admin)
    await _make_team_admin(archived, team_admin)
    stale, other = _sign_in(idle_days=20), _sign_in(idle_days=20)
    await set_user_credentials(team_admin, [stale, other], org.id)
    for credential, team_id in ((stale, team), (other, archived)):
        await routes.give_credential(
            _ctx(team_admin, org.id, team_id),
            credential.id,
            routes.GiveCredentialRequest(team_id=team_id, confirm_sign_in=True),
        )
    await prisma.models.Team.prisma().update(
        where={"id": archived}, data={"archivedAt": datetime.now(UTC)}
    )
    # A deleted organization's own sign-in is no one's to refresh either.
    gone = await orgs_db.create_org("Gone keys org", f"gone-key-{_hex()}", owner)
    orphan = _sign_in(idle_days=20)
    await set_user_credentials(owner, [orphan], gone.id)
    await routes.give_credential(
        _ctx(owner, gone.id, None),
        orphan.id,
        routes.GiveCredentialRequest(team_id=None, confirm_sign_in=True),
    )
    given_to_org = await prisma.models.AuditLog.prisma().find_first(
        where={"entityId": orphan.id}
    )
    assert given_to_org and given_to_org.action == "CREDENTIAL_GIVEN_TO_ORG"
    await prisma.models.Organization.prisma().update(
        where={"id": gone.id}, data={"deletedAt": datetime.now(UTC)}
    )

    candidates = await get_near_expiry_shared_oauth_credentials(int(time()))
    assert [
        (key, credential.id)
        for key, organization_id, credential in candidates
        if organization_id in (org.id, gone.id)
    ] == [(f"team:{team}", stale.id)]

    fresh = stale.model_copy(
        update={
            "access_token": SecretStr("fresh-access"),
            "access_token_expires_at": int(time()) + 3_600,
        }
    )
    handler = MagicMock(
        needs_refresh=MagicMock(return_value=True),
        refresh_tokens=AsyncMock(return_value=fresh),
    )
    mocker.patch.object(
        IntegrationCredentialsManager,
        "_get_oauth_handler",
        AsyncMock(return_value=handler),
    )
    # Other tests' sign-ins share the database; sweep only this test's.
    sweep = creds_manager.get_near_expiry_shared_oauth_credentials

    async def sweep_these_orgs(refresh_before: int):
        found = await sweep(refresh_before)
        return [row for row in found if row[1] in (org.id, gone.id)]

    mocker.patch.object(
        creds_manager, "get_near_expiry_shared_oauth_credentials", sweep_these_orgs
    )
    await IntegrationCredentialsManager().refresh_idle_shared_credentials()

    assert [call.args[0].id for call in handler.refresh_tokens.await_args_list] == [
        stale.id
    ]
    row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
        where={"id": stale.id}
    )
    stored = OAuth2Credentials.model_validate(
        JSONCryptor().decrypt(row.encryptedPayload)
    )
    assert stored.access_token.get_secret_value() == "fresh-access"
    assert (row.ownerType, row.ownerId, row.status) == (
        CredentialOwnerType.TEAM,
        team,
        "active",
    )
    assert await get_user_credentials(team_admin, org.id) == []
    # A refresh writes back only under the owner that holds the row.
    for owner_key, organization_id in (
        (f"team:{archived}", org.id),
        (f"team:{team}", gone.id),
    ):
        with pytest.raises(NotFoundError):
            await update_owner_credential(owner_key, organization_id, fresh)


async def _add(user_id: str, organization_id: str, team_id: str | None):
    return await routes.add_shared_credential(
        _ctx(user_id, organization_id, team_id),
        ProviderName.OPENAI,
        routes.AddSharedCredentialRequest(team_id=team_id, credentials=_api_key()),
    )


async def _webhook(user_id: str, organization_id: str, credential_id: str) -> None:
    await prisma.models.IntegrationWebhook.prisma().create(
        data={
            "userId": user_id,
            "provider": "github",
            "credentialsId": credential_id,
            "webhookType": "repo",
            "resource": "owner/repo",
            "events": ["push"],
            "config": SafeJson({}),
            "secret": _hex(),
            "providerWebhookId": _hex(),
            "organizationId": organization_id,
        }
    )


async def _owner_of(
    credential_id: str,
) -> tuple[CredentialOwnerType, str, str]:
    row = await prisma.models.IntegrationCredential.prisma().find_unique_or_raise(
        where={"id": credential_id}
    )
    return row.ownerType, row.ownerId, row.createdByUserId


def _api_key() -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="openai", api_key=SecretStr(SECRET), title="Team OpenAI key"
    )


def _sign_in(idle_days: int = 0) -> OAuth2Credentials:
    now = int(time())
    return OAuth2Credentials(
        provider="github",
        access_token=SecretStr("stale-access"),
        access_token_expires_at=now - idle_days * 86_400 + 3_600,
        refresh_token=SecretStr("refresh"),
        refresh_token_expires_at=now + 60 * 86_400,
        scopes=["repo"],
        title="Team GitHub",
    )


async def _erase(user_id: str) -> None:
    """The erasure's steps that change rows, as account_erasure_db_test runs
    them, without the routine's outside services."""
    subject = await load_subject(user_id)
    plan = await plan_transfer(user_id)
    subject.shared_graph_ids = plan.graph_ids
    subject.kept_listing_ids = plan.listing_ids
    await clear_other_members(subject, dry_run=False)
    await transfer_shared_agents(subject, dry_run=False)
    await delete_marketplace(subject, dry_run=False)
    await delete_rows(subject, dry_run=False)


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
        {"sub": str(uuid.uuid4()), "email": f"team-key-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"Team keys team {_hex()}", "orgId": organization_id}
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
