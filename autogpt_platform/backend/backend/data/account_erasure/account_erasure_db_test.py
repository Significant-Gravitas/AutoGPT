"""Against the real schema.

An account with a published agent (and the sub-agent it runs) that another
account has in its library and has run, a private agent in a folder, a draft
listing, a published skill with a file, reviews both ways, a credit ledger and
a personal org is closed the way Settings closes it (`close_account`, SECRT-2877), and its deletion
request is then processed:
- it is pending only once its 14 days to keep it are over, the erasure claims
  it before any step, and the confirmation the close did not send goes out
  first, to its address;
- its published agent, sub-agent and listing go to the "deleted user"
  account, the listing still taken down, and the other account can still
  open and run the agent;
- everything else of the account goes, including its auth identity and its
  skill listing with the listing's version and file (not left ownerless), and
  the orphan-healing job finds nothing to bring it back from;
- the ledger stays, stripped of the block inputs and personal Stripe details;
- the request stays, marked done, and is no longer pending;
- a rerun can't claim it again and changes nothing.

A request is claimed only once its 14 days are over and only while it is
still there: a Keep before the claim wins, and one after it is too late.

An account erased while banned leaves a ban record (a keyed hash of its
address), which sign-up finds; one that is not banned leaves none.

An account whose agents live in an org another member is active in, closed by
a request made by email: the org-home and team agents (which every member, or
the team, can open, though nobody has added or run them) go to the
placeholder with their org and team, as does its listing there, while an org
whose only other member is suspended goes with the account and that member's
listing in it moves to their own personal org.

An account's workflow in a team neither the org's owner nor an admin is in
goes to the team's longest-standing member, a billing manager like any other.

An account that registered an OAuth app another account still has a live
grant to is not erased until the operator moves or disables the app.

An account alone in a team organization goes with everything in its teams,
whose keys refuse a team's delete while the team holds a row. So does one
where another member, suspended or not yet fully removed, still has work in
a team: their part goes first, as their removal would take it.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal
from unittest.mock import AsyncMock

import httpx
import prisma
import prisma.enums
import prisma.models
import prisma.types
import pytest
from e2b import SandboxException, SandboxState

from backend.api.external.fastapi_app import external_api
from backend.api.features.search.embeddings import (
    EMBEDDING_DIM,
    store_content_embedding,
)
from backend.blocks.agent import AgentExecutorBlock
from backend.copilot.tools.e2b_sandbox import SandboxOwner
from backend.data.account_deletion import ReopenOutcome, close_account, reopen_account
from backend.data.account_erasure import (
    ban_record,
    computers,
    org_segment,
    other_members,
    request,
    routine,
    shared_agents,
    stops,
)
from backend.data.account_erasure.database import delete_rows
from backend.data.account_erasure.deleted_user import DELETED_USER_ID, DELETED_USER_NAME
from backend.data.account_erasure.models import StepReport, StepStatus, Subject
from backend.data.account_erasure.other_members import clear_other_members
from backend.data.account_erasure.preflight import find_blockers, load_subject
from backend.data.account_erasure.shared_agents import (
    _transfer,
    hand_over_from_leaving_org,
    plan_transfer,
)
from backend.data.account_erasure.sole_orgs import (
    MemberActiveAgainError,
    check_sole_orgs,
)
from backend.data.account_erasure.storage import kept_media
from backend.data.account_erasure.testing import FakeE2B, erase_account_rows
from backend.data.auth.oauth import create_access_token
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.data.execution import ExecutionContext
from backend.data.graph import get_graph, move_graph_to_organization
from backend.data.redis_client import get_redis_async
from backend.data.tenancy import tenancy_for_new_row
from backend.data.user import find_orphaned_auth_identities, get_or_create_user
from backend.util.json import SafeJson
from backend.util.sandbox_metadata import SandboxMetadata
from backend.util.test import SpinTestServer

# Every account `_account` made in the running test, in order.
_made: list[str] = []


@pytest.fixture(autouse=True)
async def _erase_what_the_test_left():
    """After each test, whether it passed or not, erase the rows of every
    account it made that is still there, in the order made (an organization's
    owner, made first, before its members). A test that fails partway would
    otherwise leave what it seeded, such as a workflow in an organization
    that is gone, and the read-only check's must-be-0 test
    (check_before_tenancy_keys_db_test) would fail with it."""
    _made.clear()
    try:
        yield
    finally:
        for user_id in _made:
            if not await prisma.models.User.prisma().find_unique(where={"id": user_id}):
                continue
            try:
                await erase_account_rows(user_id)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Cleaning up test account %s failed", user_id
                )
        _made.clear()


async def _account() -> str:
    user_id = str(uuid.uuid4())
    _made.append(user_id)
    email = f"deletion-{user_id[:8]}@example.com"
    # Provisions the marketplace Profile and the personal org, as sign-up does.
    await get_or_create_user({"sub": user_id, "email": email})
    await prisma.models.AuthUser.prisma().create(
        data={"id": user_id, "name": "Sam", "email": email, "emailVerified": True}
    )
    await prisma.models.AuthSession.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "token": str(uuid.uuid4()),
            "userId": user_id,
            "expiresAt": datetime.now(UTC) + timedelta(days=1),
        }
    )
    await prisma.models.AuthAccount.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "accountId": user_id,
            "providerId": "credential",
            "userId": user_id,
        }
    )
    return user_id


async def _graph(owner_id: str, name: str, sub_graph_id: str | None = None):
    nodes = (
        {
            "Nodes": {
                "create": [
                    {
                        "agentBlockId": AgentExecutorBlock().id,
                        "constantInput": SafeJson(
                            {"graph_id": sub_graph_id, "graph_version": 1}
                        ),
                    }
                ]
            }
        }
        if sub_graph_id
        else {}
    )
    # The owner's own work, in their personal organization's default team.
    organization_id, team_id = await tenancy_for_new_row(owner_id, None)
    return await prisma.models.AgentGraph.prisma().create(
        data={
            "userId": owner_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "name": name,
            **nodes,
        }
    )


async def _listing(
    owner_id: str,
    graph,
    *,
    status=prisma.enums.SubmissionStatus.APPROVED,
    image_urls: list[str] | None = None,
    org_id: str | None = None,
) -> str:
    """A listing of `graph`, in `org_id` or the owner's personal org; the
    version ID."""
    org_id = org_id or (await tenancy_for_new_row(owner_id, None))[0]
    listing = await prisma.models.StoreListing.prisma().create(
        data={
            "slug": f"deletion-{graph.id}",
            "agentGraphId": graph.id,
            "owningUserId": owner_id,
            "owningOrgId": org_id,
            "hasApprovedVersion": status == prisma.enums.SubmissionStatus.APPROVED,
        }
    )
    version = await prisma.models.StoreListingVersion.prisma().create(
        data={
            "organizationId": org_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "name": "Deletion test agent",
            "subHeading": "Test",
            "description": "Test",
            "imageUrls": image_urls or [],
            "categories": [],
            "storeListingId": listing.id,
            "submissionStatus": status,
        }
    )
    return version.id


async def _skill_listing(owner_id: str) -> tuple[str, str, str]:
    """A published skill listing with one file: its, its version's and its
    file's IDs."""
    listing = await prisma.models.SkillListing.prisma().create(
        data={
            "slug": f"deletion-skill-{owner_id}",
            "owningUserId": owner_id,
            "hasApprovedVersion": True,
        }
    )
    version = await prisma.models.SkillListingVersion.prisma().create(
        data={
            "skillListingId": listing.id,
            "name": "Deletion test skill",
            "description": "Test",
            "body": "Test",
            "categories": [],
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
        }
    )
    await prisma.models.SkillListing.prisma().update(
        where={"id": listing.id}, data={"activeVersionId": version.id}
    )
    file = await prisma.models.SkillListingFile.prisma().create(
        data={
            "skillListingVersionId": version.id,
            "relativePath": "scripts/run.py",
            "sizeBytes": 5,
            "sha256": "x",
            "content": prisma.Base64.encode(b"print"),
        }
    )
    return listing.id, version.id, file.id


async def _list_under_personal_org(user_id: str, version_id: str) -> None:
    """As the org cutover did: the account's agents go to its personal org's
    default team and the listing to the personal org, which goes with the
    account while the listing stays. A listing's org is its agent's."""
    org = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": user_id, "isPersonal": True}
    )
    team = await prisma.models.Team.prisma().find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"AgentGraph" SET "organizationId" = $1, '
        '"teamId" = $2 WHERE "userId" = $3 AND "organizationId" IS NULL',
        org.id,
        team.id,
        user_id,
    )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"StoreListing" SET "owningOrgId" = $1 '
        'WHERE "id" = (SELECT "storeListingId" FROM '
        '{schema_prefix}"StoreListingVersion" WHERE "id" = $2)',
        org.id,
        version_id,
    )


async def _review(version_id: str, reviewer_id: str) -> None:
    await prisma.models.StoreListingReview.prisma().create(
        data={
            "storeListingVersionId": version_id,
            "reviewByUserId": reviewer_id,
            "score": 5,
        }
    )


async def _uses(other_id: str, graph, creator_id: str) -> None:
    """`other_id` adds `graph` from the marketplace and runs it."""
    creator = await prisma.models.Profile.prisma().find_unique_or_raise(
        where={"userId": creator_id}
    )
    # In their own library: their personal organization's default team.
    organization_id, team_id = await tenancy_for_new_row(other_id, None)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "userId": other_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "creatorId": creator.id,
        }
    )
    await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "userId": other_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
        }
    )


async def _holdings(user_id: str) -> list[str]:
    """Ledger rows, a library entry of its own agent in a folder, a preset
    with a saved input and a notification batch with an event. Returns the
    IDs of the input and the event, which point at their preset and batch
    with ON DELETE SET NULL and so must go explicitly."""
    for metadata in (
        {
            "graph_exec_id": "exec-1",
            "block_id": "block-1",
            "input": {"prompt": "my secret plans"},
            "reason": "Ran a block",
        },
        {
            "id": "cs_test_1",
            "payment_intent": {"id": "pi_test_1", "receipt_email": "sam@x.com"},
            "customer_details": {"email": "sam@x.com", "name": "Sam"},
            "amount_total": 500,
        },
    ):
        await prisma.models.CreditTransaction.prisma().create(
            data={
                "userId": user_id,
                "amount": 100,
                "type": prisma.enums.CreditTransactionType.GRANT,
                "metadata": SafeJson(metadata),
            }
        )
    graph = await _graph(user_id, "Own agent")
    # Where its own rows are: its personal organization and its default team.
    org_id, team_id = await tenancy_for_new_row(user_id, None)
    folder = await prisma.models.LibraryFolder.prisma().create(
        data={
            "organizationId": org_id,
            "teamId": team_id,
            "userId": user_id,
            "name": "Mine",
        }
    )
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "organizationId": org_id,
            "teamId": team_id,
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "folderId": folder.id,
        }
    )
    preset = await prisma.models.AgentPreset.prisma().create(
        data={
            "organizationId": org_id,
            "teamId": team_id,
            "userId": user_id,
            "name": "Mine",
            "description": "",
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
        }
    )
    saved_input = await prisma.models.AgentNodeExecutionInputOutput.prisma().create(
        data={
            "name": "prompt",
            "data": SafeJson("my secret plans"),
            "agentPresetId": preset.id,
        }
    )
    batch = await prisma.models.UserNotificationBatch.prisma().create(
        data={
            "organizationId": "org-test",
            "userId": user_id,
            "type": prisma.enums.NotificationType.ALERT,
        }
    )
    event = await prisma.models.NotificationEvent.prisma().create(
        data={
            "userNotificationBatchId": batch.id,
            "type": prisma.enums.NotificationType.ALERT,
            "data": SafeJson({"note": "sam@example.com"}),
        }
    )
    return [saved_input.id, event.id]


async def _verifications(user_id: str, email: str) -> list[str]:
    """A reset link (value = the user ID) and an email cooldown (identifier
    names the address, in any case) of the account; and a cooldown of an
    address that only ends like its own, which stays. The ID of the one that
    stays."""
    expires = datetime.now(UTC) + timedelta(minutes=10)
    rows = {
        f"{user_id}-reset": (f"reset-password:{uuid.uuid4()}", user_id),
        f"{user_id}-cooldown": (f"verify-email:{email.upper()}", "sent"),
        f"{user_id}-other": (f"verify-email:x.{email}", "sent"),
    }
    for row_id, (identifier, value) in rows.items():
        await prisma.models.AuthVerification.prisma().create(
            data={
                "id": row_id,
                "identifier": identifier,
                "value": value,
                "expiresAt": expires,
            }
        )
    return [f"{user_id}-other"]


async def _past_the_14_days(user_id: str) -> None:
    """Move the request's erase date into the past, as 14 days passing would."""
    await prisma.models.AccountDeletionRequest.prisma().update(
        where={"userId": user_id},
        data={"eraseAfter": datetime.now(UTC) - timedelta(minutes=1)},
    )


@pytest.fixture
def outside_services(monkeypatch):
    """The erasure's steps that reach other services, stubbed: the work stop
    (scheduler, queues), files, memory, PostHog and MailerLite. E2B has no
    computers (`FakeE2B`). The confirmation email is captured."""
    FakeE2B.install(monkeypatch)
    for name in (
        "stop_work",
        "delete_files",
        "delete_memory",
        "delete_posthog_person",
        "forget_mailerlite_subscriber",
    ):
        step = name.removeprefix("delete_").removeprefix("forget_")

        async def done(subject: Subject, *, dry_run: bool, _step=step):
            return StepReport(name=_step, status=StepStatus.DONE)

        monkeypatch.setattr(routine, name, done)
    sent = AsyncMock()
    monkeypatch.setattr(request, "send_account_deleted_email", sent)
    return sent


@pytest.mark.asyncio(loop_scope="session")
async def test_the_accounts_cloud_computers_end_with_it(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Running and paused. With E2B down the account stays, and its request open,
    for a later run to finish."""
    user_id, other_id = await _account(), await _account()
    # The two keys are one E2B team's, so both list each computer.
    e2b = FakeE2B.install(monkeypatch, key="chats", steps_key="steps")

    def made_for(person: str, owner: str) -> dict[str, str]:
        return SandboxMetadata.for_copilot(owner, "shell", user_id=person).as_e2b()

    theirs = made_for(user_id, "session:one")
    e2b.boxes = {
        "running": (SandboxState.RUNNING, theirs),
        "paused": (SandboxState.PAUSED, made_for(user_id, "expert:two")),
        "a step's": (
            SandboxState.PAUSED,
            SandboxMetadata.for_block(
                ExecutionContext(user_id=user_id, graph_exec_id="run"), "code", "block"
            ).as_e2b(),
        ),
        "another account's": (
            SandboxState.PAUSED,
            made_for(other_id, "session:three"),
        ),
        "another deployment's": (
            SandboxState.PAUSED,
            {**theirs, "autogpt_env": "another"},
        ),
    }
    everything = dict(e2b.boxes)
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.SETTINGS)
    await _past_the_14_days(user_id)

    dry = await routine.erase_account(user_id)
    counted = next(step for step in dry.steps if step.name == "computers")
    assert counted.counts == {"computers": 3} and e2b.boxes == everything

    e2b.down = True
    stopped = await routine.erase_account(user_id, dry_run=False)
    assert stopped.failed and stopped.steps[-1].name == "computers"
    assert (await _left_of(user_id))["user"] == 1
    assert user_id in await request.pending_user_ids()

    e2b.down = False
    finished = await routine.erase_account(user_id, dry_run=False)
    assert finished.complete, finished
    assert set(e2b.boxes) == {"another account's", "another deployment's"}
    assert (await _left_of(user_id))["user"] == 0
    assert user_id not in await request.pending_user_ids()


@pytest.mark.asyncio(loop_scope="session")
async def test_only_what_is_tagged_as_the_accounts_is_ended(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
):
    """Even if E2B lists more than was asked for: nothing brings one back."""
    subject = Subject(user_id=str(uuid.uuid4()))
    theirs = SandboxMetadata.for_copilot(
        "session:one", "shell", user_id=subject.user_id
    ).as_e2b()
    untagged = {key: tag for key, tag in theirs.items() if key != "autogpt_user"}
    others = {
        "another user's": {**theirs, "autogpt_user": str(uuid.uuid4())},
        "production's": {**theirs, "autogpt_env": "prod"},
        "another product's": {**theirs, "service": "pr-reviewer"},
        "nobody's": untagged,
        "an empty user's": {**theirs, "autogpt_user": ""},
        "untagged": {},
    }
    e2b = FakeE2B.install(monkeypatch)
    e2b.lists_everything = True
    e2b.boxes = {
        box: (SandboxState.PAUSED, tags)
        for box, tags in {**others, "theirs": theirs}.items()
    }

    report = await computers.end_computers(subject, dry_run=False)
    assert report.counts == {"computers": 1}
    assert set(e2b.boxes) == set(others)

    with pytest.raises(ValueError):
        await computers.end_computers(Subject(user_id=""), dry_run=False)
    assert set(e2b.boxes) == set(others)


@pytest.mark.asyncio(loop_scope="session")
async def test_each_keys_computers_end_and_one_that_wont_fails_the_step(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
):
    subject = Subject(user_id=str(uuid.uuid4()))
    e2b = FakeE2B.install(monkeypatch, key="chats", steps_key="steps")
    e2b.only_under = {"a chat's": "chats", "a step's": "steps"}
    theirs = SandboxMetadata.for_copilot("block:one", "code", user_id=subject.user_id)
    e2b.boxes = {box: (SandboxState.RUNNING, theirs.as_e2b()) for box in e2b.only_under}
    e2b.stuck = {"a step's"}

    with pytest.raises(ConnectionError):
        await computers.end_computers(subject, dry_run=False)
    assert set(e2b.boxes) == {"a step's"}
    e2b.stuck = set()
    await computers.end_computers(subject, dry_run=False)
    assert not e2b.boxes


@pytest.mark.asyncio(loop_scope="session")
async def test_an_erasure_tried_again_without_the_key_isnt_held_by_one_that_ended(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    user_id = await _account()
    ended, replaced = [
        SandboxOwner(kind="session", id=await _chat(user_id)) for _ in range(2)
    ]
    redis = await get_redis_async()
    await redis.set(ended.key(), "ended", ex=600)
    # Its chat has had another since, which this list doesn't have.
    await redis.set(replaced.key(), "newer", ex=600)
    e2b = FakeE2B.install(monkeypatch)
    e2b.boxes = {
        box: (SandboxState.PAUSED, owner.creation_metadata(user_id=user_id))
        for box, owner in (("ended", ended), ("older", replaced))
    }
    subject = await load_subject(user_id)

    await computers.end_computers(subject, dry_run=False)
    assert not e2b.boxes
    assert await redis.get(ended.key()) is None
    assert await redis.get(replaced.key()) == "newer"

    FakeE2B.install(monkeypatch, key="")
    held = await computers.end_computers(subject, dry_run=False)
    assert (held.status, held.counts) == (StepStatus.SKIPPED, {"computers": 1})
    await redis.delete(replaced.key())
    passed = await computers.end_computers(subject, dry_run=False)
    assert passed.status == StepStatus.DONE


@pytest.mark.asyncio(loop_scope="session")
async def test_the_computer_somebody_elses_turn_made_for_their_chat_ends_too(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    user_id, other_id = await _account(), await _account()
    chat, gone, reused, reused_too = [
        SandboxOwner(kind="session", id=await _chat(user_id)) for _ in range(4)
    ]
    expert = SandboxOwner(kind="expert", id=await _expert(user_id))
    elsewhere = SandboxOwner(kind="session", id=await _chat(other_id))
    redis = await get_redis_async()
    e2b = FakeE2B.install(monkeypatch, key="chats", steps_key="steps")
    # Each is refused by the other key. That holds nothing up, whichever is asked
    # first: the key that finds the computer says whose it is.
    e2b.only_under = {
        "theirs": "steps",
        "another chat's": "chats",
        "another deployment's": "steps",
    }
    e2b.boxes = {
        "theirs": (
            SandboxState.PAUSED,
            chat.creation_metadata(user_id=other_id),
        ),
        "their expert's": (
            SandboxState.PAUSED,
            expert.creation_metadata(user_id=other_id),
        ),
        "another chat's": (
            SandboxState.PAUSED,
            elsewhere.creation_metadata(user_id=other_id),
        ),
        "another deployment's": (
            SandboxState.PAUSED,
            {
                **reused_too.creation_metadata(user_id=user_id),
                "autogpt_env": "another",
            },
        ),
    }
    records = {
        chat: "theirs",
        expert: "their expert's",
        gone: "no more",
        reused: "another chat's",
        reused_too: "another deployment's",
    }
    for owner, box in records.items():
        await redis.set(owner.key(), box, ex=600)
    await redis.set(chat.display_key(), "theirs", ex=600)
    await redis.set(chat.stream_key(), "a password", ex=600)
    subject = await load_subject(user_id)
    everything = set(e2b.boxes)
    try:
        dry = await computers.end_computers(subject, dry_run=True)
        assert (dry.status, dry.counts) == (StepStatus.WOULD_DO, {"computers": 2})
        assert set(e2b.boxes) == everything

        report = await computers.end_computers(subject, dry_run=False)

        assert (report.status, report.counts) == (StepStatus.DONE, {"computers": 2})
        assert set(e2b.boxes) == {"another chat's", "another deployment's"}
        assert await redis.get(chat.key()) is None
        assert await redis.get(chat.display_key()) is None
        assert await redis.get(chat.stream_key()) is None
    finally:
        for owner in records:
            for key in (owner.key(), owner.display_key(), owner.stream_key()):
                await redis.delete(key)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_that_finds_nothing_isnt_taken_for_nothing_left(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """As with another E2B team's key, or another `APP_ENV` than the workers'."""
    user_id, other_id = await _account(), await _account()
    owner = SandboxOwner(kind="session", id=await _chat(user_id))
    redis = await get_redis_async()
    await redis.set(owner.key(), "a-box", ex=600)
    theirs = owner.creation_metadata(user_id=user_id)
    e2b = FakeE2B.install(monkeypatch)
    e2b.boxes = {"a-box": (SandboxState.PAUSED, {**theirs, "autogpt_env": "another"})}
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.SETTINGS)
    await _past_the_14_days(user_id)
    try:
        stopped = await routine.erase_account(user_id, dry_run=False)
        assert stopped.failed and stopped.steps[-1].name == "computers"
        assert "APP_ENV" in stopped.steps[-1].note
        assert "have ended already or were made with" in stopped.steps[-1].note
        assert set(e2b.boxes) == {"a-box"}
        assert user_id in await request.pending_user_ids()

        # The key finds this deployment's, so the one on record is simply gone.
        elsewhere = SandboxOwner(kind="session", id="another-chat")
        e2b.boxes = {
            "other": (
                SandboxState.PAUSED,
                elsewhere.creation_metadata(user_id=other_id),
            )
        }
        assert (await routine.erase_account(user_id, dry_run=False)).complete
        assert set(e2b.boxes) == {"other"}
    finally:
        await redis.delete(owner.key())


@pytest.mark.asyncio(loop_scope="session")
async def test_their_own_computer_shows_the_key_is_right_before_it_ends(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    user_id = await _account()
    chat, gone = [
        SandboxOwner(kind="session", id=await _chat(user_id)) for _ in range(2)
    ]
    redis = await get_redis_async()
    await redis.set(gone.key(), "no more", ex=600)
    e2b = FakeE2B.install(monkeypatch)
    e2b.boxes = {
        "the only one": (SandboxState.PAUSED, chat.creation_metadata(user_id=user_id))
    }
    try:
        report = await computers.end_computers(
            await load_subject(user_id), dry_run=False
        )
        assert (report.status, report.counts) == (StepStatus.DONE, {"computers": 1})
        assert not e2b.boxes
    finally:
        await redis.delete(gone.key())


@pytest.mark.asyncio(loop_scope="session")
async def test_a_computer_on_record_that_every_key_is_refused_fails_the_step(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    user_id, other_id = await _account(), await _account()
    owner = SandboxOwner(kind="session", id=await _chat(user_id))
    redis = await get_redis_async()
    await redis.set(owner.key(), "a-box", ex=600)
    e2b = FakeE2B.install(monkeypatch, key="chats", steps_key="steps")
    e2b.only_under = {"a-box": "neither"}
    elsewhere = SandboxOwner(kind="session", id="another-chat")
    e2b.boxes = {
        "a-box": (SandboxState.PAUSED, owner.creation_metadata(user_id=other_id)),
        # Shows the key is right, so nothing else holds the step.
        "other": (SandboxState.PAUSED, elsewhere.creation_metadata(user_id=other_id)),
    }
    try:
        with pytest.raises(SandboxException):
            await computers.end_computers(await load_subject(user_id), dry_run=False)
        assert set(e2b.boxes) == {"a-box", "other"}
    finally:
        await redis.delete(owner.key())


@pytest.mark.asyncio(loop_scope="session")
async def test_a_workflow_steps_computer_doesnt_show_the_chats_key_is_right(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """The chats' key is another E2B team's, and the steps' key the workers'."""
    user_id, other_id = await _account(), await _account()
    owner = SandboxOwner(kind="session", id=await _chat(user_id))
    redis = await get_redis_async()
    await redis.set(owner.key(), "a-box", ex=600)
    e2b = FakeE2B.install(monkeypatch, key="chats", steps_key="steps")
    e2b.boxes = {
        box: (
            SandboxState.PAUSED,
            SandboxMetadata.for_block(
                ExecutionContext(user_id=person, graph_exec_id="run"), "code", "block"
            ).as_e2b(),
        )
        for box, person in (("their step's", user_id), ("a step's", other_id))
    }
    subject = await load_subject(user_id)
    try:
        held = await computers.end_computers(subject, dry_run=False)
        assert (held.status, held.counts) == (StepStatus.SKIPPED, {"computers": 1})
        # What it did find has ended: a run told to pass this step ends nothing.
        assert set(e2b.boxes) == {"a step's"}

        elsewhere = SandboxOwner(kind="session", id="another-chat")
        e2b.boxes["another chat's"] = (
            SandboxState.PAUSED,
            elsewhere.creation_metadata(user_id=other_id),
        )
        passed = await computers.end_computers(subject, dry_run=False)
        assert passed.status == StepStatus.DONE
    finally:
        await redis.delete(owner.key())


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", ["session", "expert"])
async def test_without_a_key_only_a_computer_on_record_stops_the_erasure(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    kind: Literal["session", "expert"],
):
    """A stack without E2B sets nothing for this."""
    without, with_one = await _account(), await _account()
    FakeE2B.install(monkeypatch, key="")
    being_made = SandboxOwner(kind="session", id=await _chat(without)).key()
    owner = await (_chat if kind == "session" else _expert)(with_one)
    record = SandboxOwner(kind=kind, id=owner).key()
    redis = await get_redis_async()
    await redis.set(record, "a-box", ex=600)
    # What holds the place of one that never came to be.
    await redis.set(being_made, "creating", ex=600)
    try:
        for user_id in (without, with_one):
            assert await close_account(
                user_id, prisma.enums.AccountDeletionSource.SETTINGS
            )
            await _past_the_14_days(user_id)

        assert (await routine.erase_account(without, dry_run=False)).complete

        stopped = await routine.erase_account(with_one, dry_run=False)
        assert stopped.failed and stopped.steps[-1].name == "computers"
        assert "E2B_API_KEY" in stopped.steps[-1].note
        assert with_one in await request.pending_user_ids()
    finally:
        await redis.delete(record)
        await redis.delete(being_made)
    assert (await routine.erase_account(with_one, dry_run=False)).complete


async def _expert(user_id: str) -> str:
    expert = await prisma.models.Expert.prisma().create(
        data={
            "name": "Ada",
            "role": "Analyst",
            "identity": "You are Ada.",
            "ownerUserId": user_id,
        }
    )
    return expert.id


async def _left_of(user_id: str) -> dict[str, int]:
    return {
        "user": await prisma.models.User.prisma().count(where={"id": user_id}),
        "identity": await prisma.models.AuthUser.prisma().count(where={"id": user_id}),
        "sessions": await prisma.models.AuthSession.prisma().count(
            where={"userId": user_id}
        ),
        "sign_in_accounts": await prisma.models.AuthAccount.prisma().count(
            where={"userId": user_id}
        ),
        "personal_orgs": await prisma.models.Organization.prisma().count(
            where={"bootstrapUserId": user_id}
        ),
        "graphs": await prisma.models.AgentGraph.prisma().count(
            where={"userId": user_id}
        ),
        "listings": await prisma.models.StoreListing.prisma().count(
            where={"owningUserId": user_id}
        ),
        "chats": await prisma.models.ChatSession.prisma().count(
            where={"userId": user_id}
        ),
        "chat_embeddings": await prisma.models.UnifiedContentEmbedding.prisma().count(
            where={"userId": user_id}
        ),
    }


async def _chat(user_id: str) -> str:
    """A titled chat with a message, and its title's search embedding."""
    session = await prisma.models.ChatSession.prisma().create(
        data={
            "organizationId": "org-test",
            "userId": user_id,
            "title": "Plans for my startup",
        }
    )
    await prisma.models.ChatMessage.prisma().create(
        data={"sessionId": session.id, "role": "user", "sequence": 0, "content": "hi"}
    )
    await store_content_embedding(
        content_type=prisma.enums.ContentType.CHAT_SESSION,
        content_id=session.id,
        embedding=[0.0] * EMBEDDING_DIM,
        searchable_text="Plans for my startup",
        metadata={"title": "Plans for my startup"},
        user_id=user_id,
    )
    return session.id


@pytest.mark.asyncio(loop_scope="session")
async def test_a_closed_account_is_erased_and_its_shared_agents_keep_working(
    server: SpinTestServer, outside_services: AsyncMock
):
    user_id = await _account()
    other_id = await _account()
    sub_agent = await _graph(user_id, "Sub-agent")
    published = await _graph(user_id, "Published agent", sub_graph_id=sub_agent.id)
    image = f"https://storage.googleapis.com/media/users/{user_id}/images/a.png"
    own_version = await _listing(user_id, published, image_urls=[image])
    await _list_under_personal_org(user_id, own_version)
    draft = await _graph(user_id, "Draft agent")
    await _listing(user_id, draft, status=prisma.enums.SubmissionStatus.DRAFT)
    skill, skill_version, skill_file = await _skill_listing(user_id)
    other_version = await _listing(other_id, await _graph(other_id, "Theirs"))
    await _review(other_version, user_id)
    await _review(own_version, other_id)
    await _uses(other_id, published, creator_id=user_id)
    left_behind = await _holdings(user_id)
    chat_id = await _chat(user_id)
    seeded = await _left_of(user_id)
    assert (seeded["chats"], seeded["chat_embeddings"]) == (1, 1)
    email = f"deletion-{user_id[:8]}@example.com"
    kept_verification = await _verifications(user_id, email)

    plan = await plan_transfer(user_id)
    assert sorted(plan.graph_ids) == sorted([published.id, sub_agent.id])
    assert len(plan.listing_ids) == 1
    dry = await delete_rows(await load_subject(user_id), dry_run=True)
    assert dry.counts["user"] == 1
    assert dry.counts["credit_transactions_scrubbed"] == 2

    # Closed from Settings, with the confirmation email not sent.
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.SETTINGS)
    assert user_id not in await request.pending_user_ids()
    assert "not_due" in await _blocker_names(user_id)
    await _past_the_14_days(user_id)
    assert user_id in await request.pending_user_ids()
    subject = await load_subject(user_id)
    subject.kept_listing_ids = (await plan_transfer(user_id)).listing_ids

    report = await routine.erase_account(user_id, dry_run=False)

    assert report.complete, report
    outside_services.assert_awaited_once()
    assert outside_services.await_args.args[:2] == (
        email,
        prisma.enums.AccountDeletionSource.SETTINGS,
    )
    assert set((await _left_of(user_id)).values()) == {0}
    # Deleted by the erasure itself, not by the account's cascade: a database
    # can lack that foreign key, and then only this delete removes the chat.
    database_step = next(s for s in report.steps if s.name == "database")
    assert database_step.counts["chat_sessions"] == 1
    assert not await prisma.models.ChatMessage.prisma().count(
        where={"sessionId": chat_id}
    )
    saved_input_id, event_id = left_behind
    assert not await prisma.models.AgentNodeExecutionInputOutput.prisma().count(
        where={"id": saved_input_id}
    )
    assert not await prisma.models.NotificationEvent.prisma().count(
        where={"id": event_id}
    )
    # Gone, not left behind with no owner (which reads as a platform skill).
    assert not await prisma.models.SkillListing.prisma().count(where={"id": skill})
    assert not await prisma.models.SkillListingVersion.prisma().count(
        where={"id": skill_version}
    )
    assert not await prisma.models.SkillListingFile.prisma().count(
        where={"id": skill_file}
    )
    done = await prisma.models.AccountDeletionRequest.prisma().find_unique_or_raise(
        where={"userId": user_id}
    )
    assert done.confirmationSentAt is not None
    assert done.startedAt is not None
    assert done.completedAt is not None
    assert user_id not in await request.pending_user_ids()
    verifications = await prisma.models.AuthVerification.prisma().find_many(
        where={"id": {"startswith": user_id}}
    )
    assert [row.id for row in verifications] == kept_verification
    # The published agent, its sub-agent and its listing now belong to the
    # placeholder, with the other's review on it. The close took the listing
    # down, and the erasure does not put it back up.
    for graph in (published, sub_agent):
        kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
            where={"id": graph.id}
        )
        assert kept.userId == DELETED_USER_ID
    assert not await prisma.models.AgentGraph.prisma().count(where={"id": draft.id})
    version = await prisma.models.StoreListingVersion.prisma().find_unique_or_raise(
        where={"id": own_version}, include={"StoreListing": True}
    )
    assert version.StoreListing and version.StoreListing.owningUserId == (
        DELETED_USER_ID
    )
    assert version.StoreListing.isDeleted
    assert version.submissionStatus == prisma.enums.SubmissionStatus.APPROVED
    # Its org went with the account, so the listing and its versions are in the
    # placeholder's own org.
    placeholder_org, _ = await tenancy_for_new_row(DELETED_USER_ID, None)
    assert (version.StoreListing.owningOrgId, version.organizationId) == (
        placeholder_org,
        placeholder_org,
    )
    assert await prisma.models.StoreListingReview.prisma().count(
        where={"storeListingVersionId": own_version}
    )
    placeholder = await prisma.models.Profile.prisma().find_unique_or_raise(
        where={"userId": DELETED_USER_ID}
    )
    assert placeholder.name == DELETED_USER_NAME

    # The other account keeps its library entry (now by the placeholder),
    # its run, and can still open the agent with its sub-agent.
    entry = await prisma.models.LibraryAgent.prisma().find_first_or_raise(
        where={"userId": other_id, "agentGraphId": published.id}
    )
    assert entry.creatorId == placeholder.id
    assert await prisma.models.AgentGraphExecution.prisma().count(
        where={"userId": other_id, "agentGraphId": published.id}
    )
    opened = await get_graph(
        published.id, published.version, other_id, include_subgraphs=True
    )
    assert opened is not None
    assert [g.id for g in opened.sub_graphs] == [sub_agent.id]
    # The listing's image is kept; nothing else of the account's is.
    assert await kept_media(subject) == {f"users/{user_id}/images/a.png"}

    # The ledger stays, without the block input or the Stripe customer.
    ledger = await prisma.models.CreditTransaction.prisma().find_many(
        where={"userId": user_id}
    )
    metadata = [row.metadata for row in ledger]
    assert len(metadata) == 2
    assert {"graph_exec_id": "exec-1", "block_id": "block-1"} in metadata
    assert {
        "id": "cs_test_1",
        "payment_intent": "pi_test_1",
        "amount_total": 500,
    } in metadata
    assert [row.amount for row in ledger] == [100, 100]

    # The other account is untouched; only the review the deleted account
    # wrote on its listing is gone.
    assert (await _left_of(other_id))["user"] == 1
    assert await prisma.models.StoreListingVersion.prisma().count(
        where={"id": other_version}
    )
    assert not await prisma.models.StoreListingReview.prisma().count(
        where={"reviewByUserId": user_id}
    )

    # A rerun finds nothing, can't claim the finished request and sends
    # nothing: it only repeats the PostHog delete.
    again = await delete_rows(await load_subject(user_id), dry_run=False)
    assert set(again.counts.values()) == {0}
    assert await plan_transfer(user_id) == type(plan)()
    rerun = await routine.erase_account(user_id, dry_run=False)
    assert rerun.not_claimed == "erased already"
    assert [step.status for step in rerun.steps] == [StepStatus.DONE]
    assert not rerun.failed
    outside_services.assert_awaited_once()
    after = await prisma.models.AccountDeletionRequest.prisma().find_unique_or_raise(
        where={"userId": user_id}
    )
    assert (after.startedAt, after.completedAt) == (done.startedAt, done.completedAt)

    # The healing job finds no orphaned identity to re-create the account
    # from. (Its query, read-only: healing would provision other tests' rows.)
    orphans = await find_orphaned_auth_identities(
        datetime.now(UTC) + timedelta(minutes=1), limit=10_000
    )
    assert user_id not in {orphan.id for orphan in orphans}

    await erase_account_rows(other_id)


async def _org(owner: str, *members: tuple[str, str]) -> str:
    """An org of `owner`, its one owner, with these other (user ID, status)
    members."""
    org = await prisma.models.Organization.prisma().create(
        data={"name": "Deletion test org", "slug": f"deletion-{uuid.uuid4()}"}
    )
    for user_id, status, is_owner in [(owner, "ACTIVE", True)] + [
        (user_id, status, False) for user_id, status in members
    ]:
        await prisma.models.OrgMember.prisma().create(
            data={
                "orgId": org.id,
                "userId": user_id,
                "isOwner": is_owner,
                "status": prisma.enums.OrgMemberStatus(status),
            }
        )
    return org.id


@pytest.mark.asyncio(loop_scope="session")
async def test_agents_others_in_the_org_can_open_go_to_someone_there(
    server: SpinTestServer,
):
    """An org resource's owner must be an active member of its org and team,
    which the "deleted user" placeholder never is: what stays in an org goes
    to its owner, or to someone in the agent's team so it stays there."""
    user_id = await _account()
    colleague = await _account()
    teammate = await _account()
    # An org has one owner: here the colleague, who keeps it.
    shared_org = await _org(colleague, (user_id, "ACTIVE"), (teammate, "ACTIVE"))
    # Teams the account shares: with the org's owner, and with someone else.
    team = await _team(shared_org, colleague, user_id)
    their_team = await _team(shared_org, teammate, user_id)
    # Teams only the account is in. Nobody else can open the first's agents;
    # the colleague has the second's in their library.
    solo_team = await _team(shared_org, user_id)
    left_team = await _team(shared_org, user_id)
    solo_team_agent = await _agent(user_id, shared_org, solo_team)
    org_home = await _agent(user_id, shared_org)
    team_agent = await _agent(user_id, shared_org, team)
    their_team_agent = await _agent(user_id, shared_org, their_team)
    left_team_agent = await _agent(user_id, shared_org, left_team)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": colleague,
            "agentGraphId": left_team_agent.id,
            "agentGraphVersion": left_team_agent.version,
            "organizationId": shared_org,
        }
    )
    # The org's library shows the org agent through the account's own entry.
    own_entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": org_home.id,
            "agentGraphVersion": org_home.version,
            "isCreatedByUser": True,
            "organizationId": shared_org,
        }
    )
    listing = await prisma.models.StoreListing.prisma().create(
        data={
            "slug": f"deletion-{org_home.id}",
            "agentGraphId": org_home.id,
            "owningUserId": user_id,
            "owningOrgId": shared_org,
        }
    )
    # Only suspended members besides the account: nobody else can open it.
    lapsed_org = await _org(user_id, (colleague, "SUSPENDED"))
    lapsed = await _agent(user_id, lapsed_org)
    personal = await prisma.models.AgentGraph.prisma().create(
        data={
            "organizationId": (await tenancy_for_new_row(user_id, None))[0],
            "userId": user_id,
            "name": "Personal agent",
        }
    )
    # Before: the colleague sees the org agent without any row of its own.
    assert await get_graph(org_home.id, None, colleague, organization_id=shared_org)
    # Account setup never made the colleague's profile, which a listing names.
    await prisma.models.Profile.prisma().delete_many(where={"userId": colleague})

    # Closed for a request made by email.
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    subject = await load_subject(user_id)
    assert subject.request_source == prisma.enums.AccountDeletionSource.EMAIL
    assert shared_org not in subject.sole_org_ids
    assert lapsed_org in subject.sole_org_ids
    assert sorted((await plan_transfer(user_id)).graph_ids) == sorted(
        [org_home.id, team_agent.id, their_team_agent.id, left_team_agent.id]
    )

    await erase_account_rows(user_id)

    for graph, owner, team_id in (
        (org_home, colleague, None),
        (team_agent, colleague, team),
        (their_team_agent, teammate, their_team),
        (left_team_agent, colleague, left_team),
    ):
        kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
            where={"id": graph.id}
        )
        assert (kept.userId, kept.organizationId, kept.teamId) == (
            owner,
            shared_org,
            team_id,
        )
    # The org's owner joined the team nobody else was left in, to keep its agent.
    assert await prisma.models.TeamMember.prisma().count(
        where={"teamId": left_team, "userId": colleague, "status": "ACTIVE"}
    )
    entry = await prisma.models.LibraryAgent.prisma().find_unique_or_raise(
        where={"id": own_entry.id}
    )
    assert (entry.userId, entry.organizationId, entry.teamId) == (
        colleague,
        shared_org,
        None,
    )
    kept_listing = await prisma.models.StoreListing.prisma().find_unique_or_raise(
        where={"id": listing.id}
    )
    assert (kept_listing.owningUserId, kept_listing.owningOrgId) == (
        colleague,
        shared_org,
    )
    opened = await get_graph(org_home.id, None, colleague, organization_id=shared_org)
    assert opened is not None
    for gone in (lapsed, personal, solo_team_agent):
        assert not await prisma.models.AgentGraph.prisma().count(where={"id": gone.id})
    assert await prisma.models.Organization.prisma().count(where={"id": shared_org})
    assert not await prisma.models.Organization.prisma().count(where={"id": lapsed_org})
    assert await prisma.models.OrgMember.prisma().count(
        where={"orgId": shared_org, "userId": colleague}
    )
    # The teammate first, so the org goes with its owner, the last one in it.
    await erase_account_rows(teammate)
    await erase_account_rows(colleague)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "heirs_role", ["member", "org billing manager", "team billing manager"]
)
async def test_the_longest_standing_teammate_takes_the_workflow_whatever_else_they_manage(
    server: SpinTestServer, heirs_role: str
):
    """With neither the org's owner nor an admin in its team, an erased
    account's workflow there goes to the team's longest-standing member and
    stays in the team. A billing manager, of the org or of the team, is a
    member there like any other: they take it, as a plain member would, and
    the member who joined after them doesn't."""
    leaving, owner, heir, newer = [await _account() for _ in range(4)]
    erased: list[str] = []
    try:
        org = await _org(
            owner, (leaving, "ACTIVE"), (heir, "ACTIVE"), (newer, "ACTIVE")
        )
        team = await _team(org, leaving, heir, newer)
        await prisma.models.TeamMember.prisma().update(
            where={"teamId_userId": {"teamId": team, "userId": newer}},
            data={"joinedAt": datetime.now(UTC) + timedelta(minutes=1)},
        )
        if heirs_role == "org billing manager":
            await prisma.models.OrgMember.prisma().update(
                where={"orgId_userId": {"orgId": org, "userId": heir}},
                data={"isBillingManager": True},
            )
        if heirs_role == "team billing manager":
            await prisma.models.TeamMember.prisma().update(
                where={"teamId_userId": {"teamId": team, "userId": heir}},
                data={"isBillingManager": True},
            )
        workflow = await _agent(leaving, org, team)

        assert await close_account(leaving, prisma.enums.AccountDeletionSource.EMAIL)
        await erase_account_rows(leaving)
        erased.append(leaving)

        kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
            where={"id": workflow.id}
        )
        who = {heir: "the heir", newer: "the newer member", owner: "the org's owner"}
        assert who.get(kept.userId, kept.userId) == "the heir"
        assert (kept.organizationId, kept.teamId) == (org, team)
        assert await get_graph(
            workflow.id, None, heir, organization_id=org, team_id=team
        ), "the heir opens it in the team"
    finally:
        # Everyone the test didn't erase, the org last with its owner, so a
        # failure leaves no account or organization behind either.
        for user_id in (leaving, newer, heir, owner):
            if user_id not in erased:
                await erase_account_rows(user_id)


async def _team(organization_id: str, *member_ids: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"Deletion team {uuid.uuid4().hex[:8]}", "orgId": organization_id}
    )
    for member_id in member_ids:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team.id, "userId": member_id}
        )
    return team.id


async def _agent(
    user_id: str, organization_id: str, team_id: str | None = None
) -> prisma.models.AgentGraph:
    data: prisma.types.AgentGraphCreateInput = {
        "userId": user_id,
        "name": "Deletion test agent",
        "organizationId": organization_id,
    }
    if team_id is not None:
        data["teamId"] = team_id
    return await prisma.models.AgentGraph.prisma().create(data=data)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_departed_members_listing_goes_with_their_part_to_their_own_org(
    server: SpinTestServer,
):
    """A listing another member, suspended, published in an org deleted with
    the account goes as their removal would take it, still theirs: its
    workflow, which someone outside the org installed, moves to that member's
    own personal org and default team, and the listing and its version with
    it, under the same slug (slugs are unique per creator, so theirs is free
    in their own org)."""
    user_id = await _account()
    colleague = await _account()
    installer = await _account()
    lapsed_org = await _org(user_id, (colleague, "ACTIVE"))
    graph = await prisma.models.AgentGraph.prisma().create(
        data={"userId": colleague, "name": "Theirs", "organizationId": lapsed_org}
    )
    colleagues_version = await _listing(colleague, graph, org_id=lapsed_org)
    installers_org, installers_team = await tenancy_for_new_row(installer, None)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": installer,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": installers_org,
            "teamId": installers_team,
        }
    )
    home_org, home_team = await tenancy_for_new_row(colleague, None)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": lapsed_org, "userId": colleague},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)

    await erase_account_rows(user_id)

    version = await prisma.models.StoreListingVersion.prisma().find_unique_or_raise(
        where={"id": colleagues_version}, include={"StoreListing": True}
    )
    assert version.StoreListing
    assert (
        version.StoreListing.owningUserId,
        version.StoreListing.owningOrgId,
        version.organizationId,
        version.teamId,
        version.StoreListing.slug,
    ) == (colleague, home_org, home_org, home_team, f"deletion-{graph.id}")
    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (kept.userId, kept.organizationId, kept.teamId) == (
        colleague,
        home_org,
        home_team,
    )
    assert not await prisma.models.Organization.prisma().count(where={"id": lapsed_org})

    # The installer's entry first: it holds the workflow (ON DELETE RESTRICT).
    await erase_account_rows(installer)
    await prisma.models.StoreListing.prisma().delete_many(
        where={"id": version.storeListingId}
    )
    await prisma.models.AgentGraph.prisma().delete_many(where={"id": graph.id})
    await erase_account_rows(colleague)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_transfer_committing_during_the_handover_keeps_its_org(
    server: SpinTestServer,
):
    """The hand-over reads the account's workflows and kept listings in its
    transaction, and a transfer both orgs approved can commit while it runs,
    moving the workflow and its listing (a listing is in its workflow's org):
    both stay where the transfer put them."""
    user_id = await _account()
    colleague = await _account()
    receiver = await _account()
    # The colleague owns the org that stays, so they take the workflow.
    kept_org = await _org(colleague, (user_id, "ACTIVE"))
    receiving_org = await _org(receiver)
    graph = await prisma.models.AgentGraph.prisma().create(
        data={"userId": user_id, "name": "Kept", "organizationId": kept_org}
    )
    await _listing(user_id, graph, org_id=kept_org)
    listing = await prisma.models.StoreListing.prisma().find_unique_or_raise(
        where={"agentGraphId": graph.id}
    )
    subject = Subject(
        user_id=user_id, shared_graph_ids=[graph.id], kept_listing_ids=[listing.id]
    )
    moved, release = asyncio.Event(), asyncio.Event()
    transfer_pid: list[int] = []

    async def transfer_in_flight() -> None:
        async with transaction() as tx:
            assert await _move_workflow_and_listing(
                graph.id, listing.id, kept_org, receiving_org, receiver, db=tx
            )
            transfer_pid.append(await _backend_pid(tx))
            moved.set()
            await release.wait()

    # A child's failure cancels the waits and surfaces; a timeout ends both.
    async with asyncio.timeout(60), asyncio.TaskGroup() as tasks:
        tasks.create_task(transfer_in_flight())
        await moved.wait()
        tasks.create_task(_transfer(subject))
        # The hand-over's update of the moved workflow waits on the transfer.
        await _waits_on_a_row_lock("AgentGraph", held_by=transfer_pid[0])
        release.set()

    after = await prisma.models.StoreListing.prisma().find_unique_or_raise(
        where={"id": listing.id}
    )
    assert (after.owningUserId, after.owningOrgId) == (receiver, receiving_org)
    workflow = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (workflow.userId, workflow.organizationId) == (receiver, receiving_org)

    await prisma.models.StoreListing.prisma().delete_many(where={"id": listing.id})
    for account in (user_id, colleague, receiver):
        await erase_account_rows(account)


async def _move_workflow_and_listing(
    graph_id: str,
    listing_id: str,
    source_org_id: str,
    target_org_id: str,
    receiver: str,
    db,
) -> int:
    """A workflow's and its listing's move to another org and owner, as a
    transfer both orgs approved makes it (`transfers.db`), only from where
    they are."""
    moved = await move_graph_to_organization(
        graph_id,
        source_organization_id=source_org_id,
        target_organization_id=target_org_id,
        new_owner_id=receiver,
        tx=db,
    )
    moved += await prisma.models.StoreListing.prisma(db).update_many(
        where={"id": listing_id, "owningOrgId": source_org_id},
        data={"owningUserId": receiver, "owningOrgId": target_org_id},
    )
    await prisma.models.StoreListingVersion.prisma(db).update_many(
        where={"storeListingId": listing_id},
        data={"organizationId": target_org_id, "teamId": None},
    )
    return moved


async def _backend_pid(db) -> int:
    rows = await db.query_raw("SELECT pg_backend_pid() AS pid")
    return int(rows[0]["pid"])


async def _waits_on_a_row_lock(relation: str, *, held_by: int) -> None:
    """Return once another connection waits for a row of *relation* that the
    transaction of backend *held_by* holds: it has taken the row's tuple lock
    and waits for that transaction to end. Fails the test after 30 s rather
    than hanging."""
    async with asyncio.timeout(30):
        while not await query_raw_with_schema(
            "SELECT 1 FROM pg_locks l JOIN pg_class c ON c.oid = l.relation"
            " WHERE l.locktype = 'tuple' AND c.relname = $1"
            " AND $2::int = ANY(pg_blocking_pids(l.pid))",
            relation,
            held_by,
        ):
            await asyncio.sleep(0.05)


async def _oauth_app(owner_id: str) -> str:
    app = await prisma.models.OAuthApplication.prisma().create(
        data={
            "name": "Deletion test app",
            "clientId": f"deletion-{uuid.uuid4()}",
            "clientSecret": "hash",
            "clientSecretSalt": "salt",
            "redirectUris": ["https://example.com/callback"],
            "scopes": [prisma.enums.APIKeyPermission.EXECUTE_GRAPH],
            "ownerId": owner_id,
        }
    )
    return app.id


async def _grant(app_id: str, user_id: str, *, revoked: bool = False) -> None:
    now = datetime.now(UTC)
    await prisma.models.OAuthRefreshToken.prisma().create(
        data={
            "token": f"deletion-{uuid.uuid4()}",
            "expiresAt": now + timedelta(days=30),
            "applicationId": app_id,
            "userId": user_id,
            "scopes": [prisma.enums.APIKeyPermission.EXECUTE_GRAPH],
            "revokedAt": now if revoked else None,
        }
    )


async def _blocker_names(user_id: str) -> list[str]:
    return [b.name for b in await find_blockers(await load_subject(user_id))]


@pytest.mark.asyncio(loop_scope="session")
async def test_workflows_in_a_sole_orgs_team_go_with_the_account(
    server: SpinTestServer,
):
    """This fork keeps personal workflows and library entries in the personal
    org's default team, whose delete they block (ON DELETE RESTRICT): the
    account goes first and takes them, then the org."""
    user_id = await _account()
    org = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": user_id, "isPersonal": True}
    )
    team = await prisma.models.Team.prisma().find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    graph = await _agent(user_id, org.id, team.id)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org.id,
            "teamId": team.id,
        }
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)

    await erase_account_rows(user_id)

    assert not await prisma.models.AgentGraph.prisma().count(where={"id": graph.id})
    assert not await prisma.models.Team.prisma().count(where={"id": team.id})
    assert not await prisma.models.Organization.prisma().count(where={"id": org.id})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_sole_orgs_team_expert_goes_with_the_account(server: SpinTestServer):
    """The team's expert and its library entry name no person, so the
    account's delete doesn't take them, and the entry names a workflow of the
    account's that nobody else uses: both go first, or nothing could."""
    user_id = await _account()
    org = await _org(user_id)
    team = await _team(org, user_id)
    graph = await _agent(user_id, org, team)
    expert, entry = await _team_expert(user_id, org, team, graph)
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": entry},
        data={
            "imageUrl": f"https://storage.googleapis.com/media/users/{user_id}/images/a.png"
        },
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    # Its files go first, while the entry that shows one is still there.
    assert await kept_media(await load_subject(user_id)) == set()

    await erase_account_rows(user_id)

    assert not await prisma.models.Expert.prisma().count(where={"id": expert})
    assert not await prisma.models.AgentGraph.prisma().count(where={"id": graph.id})
    assert not await prisma.models.Organization.prisma().count(where={"id": org})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_keeps_its_expert_when_whoever_hired_it_is_erased(
    server: SpinTestServer,
):
    """The expert stays, without its hirer's name. Their workflow, which the
    team's library entry names, goes to the deleted user, even once no expert
    has it any more."""
    user_id, other_id = await _account(), await _account()
    org = await _org(other_id)
    team = await _team(org, other_id)
    home = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": user_id, "isPersonal": True}
    )
    graph = await _agent(user_id, home.id)
    expert, entry = await _team_expert(user_id, org, team, graph)
    picture = f"users/{user_id}/images/ada.png"
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": entry},
        data={"imageUrl": f"https://storage.googleapis.com/media/{picture}"},
    )
    await prisma.models.ExpertWorkflow.prisma().delete_many(where={"expertId": expert})
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)

    subject = await erase_account_rows(user_id)

    assert await kept_media(subject) == {picture}
    kept = await prisma.models.Expert.prisma().find_unique_or_raise(
        where={"id": expert}
    )
    assert (kept.teamId, kept.createdByUserId) == (team, None)
    assert await prisma.models.LibraryAgent.prisma().count(where={"id": entry})
    moved = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert moved.userId == DELETED_USER_ID


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("others", [True, False], ids=["others there", "nobody else"])
async def test_a_listing_a_teams_expert_has_is_kept_while_others_are_there(
    server: SpinTestServer, others: bool
):
    """By the install alone, with no library entry left: the listed workflow
    goes to the deleted user while somebody else is in the expert's
    organization, and with the account when nobody is."""
    user_id, other_id = await _account(), await _account()
    org = await _org(user_id, *([(other_id, "ACTIVE")] if others else []))
    team = await _team(org, *([user_id, other_id] if others else [user_id]))
    home = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": user_id, "isPersonal": True}
    )
    graph = await _agent(user_id, home.id)
    version = await _listing(user_id, graph)
    expert, entry = await _team_expert(user_id, org, team, graph)
    await prisma.models.ExpertWorkflow.prisma().update_many(
        where={"expertId": expert},
        data={"storeListingVersionId": version, "libraryAgentId": None},
    )
    await prisma.models.LibraryAgent.prisma().delete(where={"id": entry})
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)

    await erase_account_rows(user_id)

    left = await prisma.models.AgentGraph.prisma().find_first(where={"id": graph.id})
    assert (left and left.userId) == (DELETED_USER_ID if others else None)
    assert await prisma.models.Expert.prisma().count(where={"id": expert}) == others
    if others:
        await erase_account_rows(other_id)


async def _team_expert(
    hirer_id: str, org: str, team: str, graph: prisma.models.AgentGraph
) -> tuple[str, str]:
    """An expert *team* owns, with *graph* on it by the team's own library
    entry: the ids of both."""
    entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org,
            "teamId": team,
        }
    )
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "visibility": prisma.enums.ResourceVisibility.TEAM,
            "organizationId": org,
            "teamId": team,
            "createdByUserId": hirer_id,
            "name": "Ada",
            "role": "",
            "identity": "You are Ada.",
            "Workflows": {"create": [{"libraryAgentId": entry.id}]},
        }
    )
    return expert.id, entry.id


@pytest.mark.asyncio(loop_scope="session")
async def test_a_sole_orgs_team_workflow_others_use_is_kept_for_them(
    server: SpinTestServer,
):
    """A workflow the account gave to its team, in an org nobody else is in,
    that another account added from the marketplace and ran: it leaves the org
    for the "deleted user" account, as one the account owned itself would, so
    the other account keeps its library entry and its run. The org's own
    entry for it goes with the org."""
    user_id, other_id = await _account(), await _account()
    org = await _org(user_id)
    team = await _team(org, user_id)
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "createdByUserId": user_id,
            "name": "Given to its team",
            "organizationId": org,
            "teamId": team,
        }
    )
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org,
            "teamId": team,
        }
    )
    await _uses(other_id, graph, user_id)
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)

    await erase_account_rows(user_id)

    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (kept.userId, kept.ownerType) == (
        DELETED_USER_ID,
        prisma.enums.OwnerType.USER,
    )
    theirs = {"agentGraphId": graph.id, "userId": other_id}
    assert await prisma.models.LibraryAgent.prisma().count(where=theirs) == 1
    assert await prisma.models.AgentGraphExecution.prisma().count(where=theirs) == 1
    assert not await prisma.models.LibraryAgent.prisma().count(
        where={"agentGraphId": graph.id, "organizationId": org}
    )
    assert not await prisma.models.Organization.prisma().count(where={"id": org})
    await erase_account_rows(other_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_oauth_app_other_accounts_use_waits_for_the_operator(
    server: SpinTestServer,
):
    developer = await _account()
    user = await _account()
    used = await _oauth_app(developer)
    await _grant(used, user)
    # Only a revoked grant: nobody uses it any more, so it goes.
    unused = await _oauth_app(developer)
    await _grant(unused, user, revoked=True)
    assert await close_account(developer, prisma.enums.AccountDeletionSource.SETTINGS)
    await _past_the_14_days(developer)

    assert await _blocker_names(developer) == ["oauth_apps_in_use"]

    # Disabled, it already works for nobody: the erasure may delete it.
    await prisma.models.OAuthApplication.prisma().update(
        where={"id": used}, data={"isActive": False}
    )
    assert await _blocker_names(developer) == []

    await erase_account_rows(developer)
    assert not await prisma.models.OAuthApplication.prisma().count(
        where={"id": {"in": [used, unused]}}
    )
    await erase_account_rows(user)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_claim_and_keep_never_both_win(server: SpinTestServer):
    user_id = await _account()
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.SETTINGS)

    # Inside the 14 days there is nothing to claim, and Keep still works.
    assert await request.claim_request(user_id) is None
    assert await reopen_account(user_id) == ReopenOutcome.REOPENED

    assert await close_account(user_id, prisma.enums.AccountDeletionSource.SETTINGS)
    await _past_the_14_days(user_id)
    claimed = await request.claim_request(user_id)
    assert claimed is not None
    first = await prisma.models.AccountDeletionRequest.prisma().find_unique_or_raise(
        where={"userId": user_id}
    )
    # Once claimed, Keep is too late even on a clock still inside the 14 days
    # (so it is startedAt that refuses it, not the date), and a second claim
    # (a run resuming a stopped erasure) keeps the first date.
    before_the_end = first.eraseAfter - timedelta(hours=1)
    assert await reopen_account(user_id, now=before_the_end) == ReopenOutcome.TOO_LATE
    assert await request.claim_request(user_id) == claimed
    again = await prisma.models.AccountDeletionRequest.prisma().find_unique_or_raise(
        where={"userId": user_id}
    )
    assert again.startedAt == first.startedAt

    await erase_account_rows(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_banned_account_erased_leaves_a_ban_record(
    server: SpinTestServer, outside_services: AsyncMock, monkeypatch
):
    monkeypatch.setattr(ban_record.settings.secrets, "ban_record_hash_key", "test-key")
    banned = await _account()
    not_banned = await _account()
    banned_email = f"deletion-{banned[:8]}@example.com"
    not_banned_email = f"deletion-{not_banned[:8]}@example.com"
    await prisma.models.AuthUser.prisma().update(
        where={"id": banned},
        data={"banned": True, "banReason": "spam from this address"},
    )
    for user_id in (banned, not_banned):
        assert await close_account(user_id, prisma.enums.AccountDeletionSource.SETTINGS)
        await _past_the_14_days(user_id)
        assert (await routine.erase_account(user_id, dry_run=False)).complete

    assert await ban_record.is_banned_address(banned_email.upper())
    assert await ban_record.is_banned_address(banned_email.replace("@", "+again@"))
    assert not await ban_record.is_banned_address(not_banned_email)
    record = await prisma.models.AccountBanRecord.prisma().find_unique_or_raise(
        where={"emailHash": ban_record.email_hash(banned_email) or ""}
    )
    assert record.category == prisma.enums.AccountBanCategory.ADMIN
    assert record.deleteAfter - record.recordedAt == ban_record.BAN_RECORD_RETENTION

    later = record.deleteAfter + timedelta(seconds=1)
    assert not await ban_record.is_banned_address(banned_email, now=later)
    assert await ban_record.purge_expired_ban_records(now=later) >= 1
    assert not await prisma.models.AccountBanRecord.prisma().count(
        where={"id": record.id}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_longer_ban_on_another_spelling_outlasts_the_shared_record(
    server: SpinTestServer, monkeypatch
):
    """Two accounts on one mailbox share a record: the second, banned for
    good, moves its end out to 3 years, and a rerun of it changes nothing."""
    monkeypatch.setattr(ban_record.settings.secrets, "ban_record_hash_key", "test-key")
    mailbox = f"ban-{uuid.uuid4().hex[:8]}@example.com"
    first = Subject(
        user_id=str(uuid.uuid4()),
        email=mailbox.replace("@", "+one@"),
        banned=True,
        ban_expires=datetime.now(UTC) + timedelta(days=30),
    )
    second = Subject(
        user_id=str(uuid.uuid4()), email=mailbox.replace("@", "+two@"), banned=True
    )
    digest = ban_record.email_hash(mailbox) or ""

    try:
        await ban_record.keep_ban_record(first, dry_run=False)
        await ban_record.keep_ban_record(second, dry_run=False)
        record = await prisma.models.AccountBanRecord.prisma().find_unique_or_raise(
            where={"emailHash": digest}
        )
        assert record.deleteAfter - record.recordedAt == ban_record.BAN_RECORD_RETENTION

        await ban_record.keep_ban_record(second, dry_run=False)
        again = await prisma.models.AccountBanRecord.prisma().find_unique_or_raise(
            where={"emailHash": digest}
        )
        assert again.deleteAfter == record.deleteAfter
    finally:
        await prisma.models.AccountBanRecord.prisma().delete_many(
            where={"emailHash": digest}
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_account_closed_without_the_email_is_erased_without_one(
    server: SpinTestServer, outside_services: AsyncMock
):
    """`--close --now --no-email`: three closed accounts whose confirmation
    did not go out. One was closed with it skipped, one closed earlier and
    marked before the erasure, one left as it is: only that last one gets the
    late email."""
    skipped, marked, emailed = [await _account() for _ in range(3)]
    source = prisma.enums.AccountDeletionSource.EMAIL
    assert await close_account(skipped, source, confirmation_skipped=True)
    assert await close_account(marked, source)
    assert await close_account(emailed, source)
    assert await request.skip_confirmation(marked)
    for user_id in (skipped, marked, emailed):
        await _past_the_14_days(user_id)
        assert (await routine.erase_account(user_id, dry_run=False)).complete

    outside_services.assert_awaited_once()
    assert outside_services.await_args.args[0] == f"deletion-{emailed[:8]}@example.com"
    rows = await prisma.models.AccountDeletionRequest.prisma().find_many(
        where={"userId": {"in": [skipped, marked]}}
    )
    assert [(row.confirmationSkipped, row.confirmationSentAt) for row in rows] == [
        (True, None),
        (True, None),
    ]


async def _team_work(
    user_id: str, org_id: str, team_id: str
) -> dict[str, tuple[str, str]]:
    """A workflow of *user_id*'s own in *team_id* with its library entry, a
    preset, a run, a folder, an expert, a chat and a webhook there, and a
    workflow the team owns with the team's entry: each row's table and ID."""
    tenancy = {"organizationId": org_id, "teamId": team_id}
    own = await prisma.models.AgentGraph.prisma().create(
        data={"userId": user_id, "name": "Own in the team", **tenancy}
    )
    teams = await prisma.models.AgentGraph.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "createdByUserId": user_id,
            "name": "The team's",
            **tenancy,
        }
    )
    own_entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": own.id,
            "agentGraphVersion": own.version,
            "isCreatedByUser": True,
            **tenancy,
        }
    )
    team_entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "agentGraphId": teams.id,
            "agentGraphVersion": teams.version,
            "isCreatedByUser": True,
            **tenancy,
        }
    )
    preset = await prisma.models.AgentPreset.prisma().create(
        data={
            "name": "Team preset",
            "description": "",
            "userId": user_id,
            "agentGraphId": own.id,
            "agentGraphVersion": own.version,
            **tenancy,
        }
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": own.id,
            "agentGraphVersion": own.version,
            "userId": user_id,
            **tenancy,
        }
    )
    folder = await prisma.models.LibraryFolder.prisma().create(
        data={"userId": user_id, "name": "Team folder", **tenancy}
    )
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "name": "Helper",
            "role": "Helper",
            "identity": "Private",
            **tenancy,
        }
    )
    chat = await prisma.models.ChatSession.prisma().create(
        data={"userId": user_id, "title": "Team chat", **tenancy}
    )
    webhook = await prisma.models.IntegrationWebhook.prisma().create(
        data={
            "userId": user_id,
            "provider": "github",
            "credentialsId": str(uuid.uuid4()),
            "webhookType": "repo",
            "resource": "owner/repo",
            "events": ["created"],
            "config": SafeJson({}),
            "secret": uuid.uuid4().hex,
            "providerWebhookId": uuid.uuid4().hex,
            **tenancy,
        }
    )
    return {
        "own workflow": ("AgentGraph", own.id),
        "team's workflow": ("AgentGraph", teams.id),
        "own library entry": ("LibraryAgent", own_entry.id),
        "team's library entry": ("LibraryAgent", team_entry.id),
        "preset": ("AgentPreset", preset.id),
        "run": ("AgentGraphExecution", run.id),
        "folder": ("LibraryFolder", folder.id),
        "expert": ("Expert", expert.id),
        "chat": ("ChatSession", chat.id),
        "webhook": ("IntegrationWebhook", webhook.id),
    }


async def _still_there(work: dict[str, tuple[str, str]]) -> set[str]:
    there = set()
    for label, (table, row_id) in work.items():
        if await query_raw_with_schema(
            f'SELECT 1 FROM {{schema_prefix}}"{table}" WHERE "id" = $1', row_id
        ):
            there.add(label)
    return there


@pytest.mark.asyncio(loop_scope="session")
async def test_an_account_alone_in_a_team_org_goes_with_everything_in_its_teams(
    server: SpinTestServer, outside_services: AsyncMock
):
    """An account the only member of a team organization, whose two teams hold
    its own workflow, library entry, preset, run, folder, expert, chat and
    webhook and a workflow a team owns: closed and erased, everything in the
    teams goes, then the teams and the organization, though every team key
    refuses a team's delete while the team holds a row (ON DELETE RESTRICT)."""
    user_id = await _account()
    org = await _org(user_id)
    teams = [await _team(org, user_id), await _team(org, user_id)]
    work = {
        f"{label} in team {n}": row
        for n, team in enumerate(teams)
        for label, row in (await _team_work(user_id, org, team)).items()
    }
    assert await _still_there(work) == set(work)
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)

    report = await routine.erase_account(user_id, dry_run=False)

    assert report.complete, report
    assert await _still_there(work) == set()
    assert not await prisma.models.Team.prisma().count(where={"id": {"in": teams}})
    assert not await prisma.models.Organization.prisma().count(where={"id": org})
    assert set((await _left_of(user_id)).values()) == {0}


# Every table that names an organization and holds a person's part of it.
_ORG_TABLES = {
    "AgentGraph": "organizationId",
    "LibraryAgent": "organizationId",
    "LibraryFolder": "organizationId",
    "AgentPreset": "organizationId",
    "AgentGraphExecution": "organizationId",
    "ChatSession": "organizationId",
    "IntegrationWebhook": "organizationId",
    "Expert": "organizationId",
    "StoreListing": "owningOrgId",
}


async def _pointing_at(org_id: str) -> dict[str, int]:
    counts = {}
    for table, column in _ORG_TABLES.items():
        rows = await query_raw_with_schema(
            f'SELECT COUNT(*)::int AS n FROM {{schema_prefix}}"{table}" '
            f'WHERE "{column}" = $1',
            org_id,
        )
        if rows[0]["n"]:
            counts[table] = rows[0]["n"]
    return counts


@pytest.mark.parametrize("left", ["SUSPENDED", "REMOVED"])
@pytest.mark.asyncio(loop_scope="session")
async def test_an_inactive_members_part_of_a_sole_org_goes_as_their_removal_would(
    server: SpinTestServer, outside_services: AsyncMock, left: str
):
    """An account is the only active member of a team organization, where
    another member, suspended or removed while their removal didn't finish,
    still has their work in a team. The organization goes with the account,
    and their part goes first, as their removal would take it: what someone
    outside the organization uses (here, a workflow in another account's
    library) moves out of it to that member's own personal organization and
    default team, still theirs, and the rest is deleted, a workflow held only
    inside the organization included. Nothing is left pointing at the
    organization."""
    user_id, member_id, outsider = await _account(), await _account(), await _account()
    second_id = await _account()
    org = await _org(user_id, (member_id, "ACTIVE"), (second_id, "ACTIVE"))
    team = await _team(org, user_id, member_id, second_id)
    work = await _team_work(member_id, org, team)
    held = await prisma.models.AgentGraph.prisma().create(
        data={"userId": member_id, "name": "Held inside", "organizationId": org}
    )
    work |= {"held inside": ("AgentGraph", held.id)}
    work |= await _held_inside(held, team, account=user_id, member=second_id)
    used = await prisma.models.AgentGraph.prisma().create(
        data={
            "userId": member_id,
            "name": "Used outside",
            "organizationId": org,
            "teamId": team,
        }
    )
    outsider_org, outsider_team = await tenancy_for_new_row(outsider, None)
    outsiders_entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": outsider,
            "agentGraphId": used.id,
            "agentGraphVersion": used.version,
            "organizationId": outsider_org,
            "teamId": outsider_team,
        }
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": {"in": [member_id, second_id]}},
        data={"status": prisma.enums.OrgMemberStatus(left)},
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)

    report = await routine.erase_account(user_id, dry_run=False)

    assert report.complete, report
    assert not await prisma.models.Organization.prisma().count(where={"id": org})
    assert await _still_there(work) == set()
    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": used.id}
    )
    member_home, member_team = await tenancy_for_new_row(member_id, None)
    assert (kept.userId, kept.organizationId, kept.teamId) == (
        member_id,
        member_home,
        member_team,
    )
    assert await prisma.models.LibraryAgent.prisma().count(
        where={"id": outsiders_entry.id}
    )
    assert await _pointing_at(org) == {}
    # The outsider's entry first: it holds the member's workflow (RESTRICT).
    for other in (outsider, member_id, second_id):
        await erase_account_rows(other)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_file_storage_cannot_delete_keeps_its_row_and_the_request_open(
    server: SpinTestServer,
    outside_services: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """An account is the only active member of a team organization where a
    suspended member has two workspace files. Storage fails on the first file
    it is asked about and deletes the other's contents: the step clearing the
    other members' parts tries both, then stops before their rows go, so both
    files' rows are
    still there to find, the organization stays, the request stays open, and
    the stop is recorded for the page about stalled erasures with the step and
    how many files are left. The next run, with storage back, deletes both
    (the contents already gone count as deleted), finishes and clears the
    record."""
    user_id, member_id = await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    workspace = await prisma.models.UserWorkspace.prisma().upsert(
        where={"userId": member_id},
        data={"create": {"userId": member_id}, "update": {}},
    )
    files = [
        await prisma.models.UserWorkspaceFile.prisma().create(
            data={
                "workspaceId": workspace.id,
                "name": name,
                "path": f"/erasure-{uuid.uuid4()}/{name}",
                "storagePath": f"gcs://erasure-test/{uuid.uuid4()}/{name}",
                "mimeType": "text/plain",
                "sizeBytes": 5,
                "organizationId": org,
            }
        )
        for name in ("one.txt", "two.txt")
    ]
    file_ids = [file.id for file in files]
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)
    storage = _Storage()
    monkeypatch.setattr(
        org_segment, "get_workspace_storage", AsyncMock(return_value=storage)
    )

    first = await routine.erase_account(user_id, dry_run=False)

    assert not first.complete
    (step,) = [s for s in first.steps if s.name == "other_members"]
    assert step.status == StepStatus.FAILED
    assert step.note == (
        f"StoredFilesNotDeletedError: 1 of 2 stored files of member {member_id} "
        f"in organization {org} are still in storage. Run again to retry from "
        "here."
    )
    assert await asyncio.to_thread(stops.recorded_stops, [user_id]) == {
        user_id: f"other_members: {step.note}"
    }
    # Whichever file came first failed, and the other was still tried.
    paths = [file.storagePath for file in files]
    (other,) = [path for path in paths if path != storage.refused]
    assert sorted(storage.tried) == sorted(paths)
    assert storage.deleted == [other]
    assert await prisma.models.UserWorkspaceFile.prisma().count(
        where={"id": {"in": file_ids}}
    ) == len(files)
    assert await prisma.models.Organization.prisma().count(where={"id": org})
    request = await prisma.models.AccountDeletionRequest.prisma().find_unique_or_raise(
        where={"userId": user_id}
    )
    assert request.completedAt is None

    storage.refusing = False
    second = await routine.erase_account(user_id, dry_run=False)

    assert second.complete, second
    assert not await asyncio.to_thread(stops.recorded_stops, [user_id])
    # The one deleted already is deleted again: real storage counts the 404.
    assert sorted(storage.deleted) == sorted([other, *paths])
    assert not await prisma.models.UserWorkspaceFile.prisma().count(
        where={"id": {"in": file_ids}}
    )
    assert not await prisma.models.Organization.prisma().count(where={"id": org})
    await erase_account_rows(member_id)


class _Storage:
    """Stands in for workspace storage: it records each path it is asked to
    delete and each it deletes. While *refusing*, it fails on the first path
    it is asked about, every time: whichever order the files come in, a
    delete that stopped at its first failure would leave the other untried."""

    def __init__(self) -> None:
        self.refusing = True
        self.refused: str | None = None
        self.tried: list[str] = []
        self.deleted: list[str] = []

    async def delete(self, storage_path: str) -> None:
        self.tried.append(storage_path)
        if self.refusing and self.refused in (None, storage_path):
            self.refused = storage_path
            raise ConnectionError("storage unreachable")
        self.deleted.append(storage_path)


async def _held_inside(
    graph: prisma.models.AgentGraph, team_id: str, *, account: str, member: str
) -> dict[str, tuple[str, str]]:
    """What holds *graph* only inside its organization, each refusing its
    delete (ON DELETE RESTRICT): the account's library entry and preset, a
    team's entry, a grant to the team and another member's entry."""
    org_id = graph.organizationId
    of_graph = {"agentGraphId": graph.id, "agentGraphVersion": graph.version}
    accounts_entry = await prisma.models.LibraryAgent.prisma().create(
        data={"userId": account, "organizationId": org_id, **of_graph}
    )
    teams_entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "ownerType": prisma.enums.OwnerType.TEAM,
            "organizationId": org_id,
            "teamId": team_id,
            **of_graph,
        }
    )
    members_entry = await prisma.models.LibraryAgent.prisma().create(
        data={"userId": member, "organizationId": org_id, **of_graph}
    )
    preset = await prisma.models.AgentPreset.prisma().create(
        data={
            "name": "Held",
            "description": "",
            "userId": account,
            "organizationId": org_id,
            **of_graph,
        }
    )
    grant = await prisma.models.AgentGraphGrant.prisma().create(
        data={
            "principalType": prisma.enums.GrantPrincipalType.TEAM,
            "principalId": team_id,
            "organizationId": org_id,
            "createdByUserId": account,
            **of_graph,
        }
    )
    return {
        "account's entry": ("LibraryAgent", accounts_entry.id),
        "team's entry": ("LibraryAgent", teams_entry.id),
        "another member's entry": ("LibraryAgent", members_entry.id),
        "account's preset": ("AgentPreset", preset.id),
        "grant to the team": ("AgentGraphGrant", grant.id),
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_another_orgs_run_or_chat_in_a_team_of_the_org_lets_it_go(
    server: SpinTestServer, outside_services: AsyncMock
):
    """A run and a chat of another organization that name a team of the one
    going with the account (the database checks neither table's team against
    its organization) don't stop the erasure: they leave that team, staying in
    their own organization, private, and the organization goes."""
    user_id, outsider = await _account(), await _account()
    org = await _org(user_id)
    team = await _team(org, user_id)
    outsider_org, outsider_team = await tenancy_for_new_row(outsider, None)
    graph = await _agent(outsider, outsider_org, outsider_team)
    elsewhere = {
        "userId": outsider,
        "organizationId": outsider_org,
        "teamId": team,
        "visibility": prisma.enums.ResourceVisibility.TEAM,
    }
    chat = await prisma.models.ChatSession.prisma().create(
        data={"title": "Elsewhere", **elsewhere}
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            **elsewhere,
        }
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)

    report = await routine.erase_account(user_id, dry_run=False)

    assert report.complete, report
    assert not await prisma.models.Organization.prisma().count(where={"id": org})
    kept_chat = await prisma.models.ChatSession.prisma().find_unique_or_raise(
        where={"id": chat.id}
    )
    kept_run = await prisma.models.AgentGraphExecution.prisma().find_unique_or_raise(
        where={"id": run.id}
    )
    for kept in (kept_chat, kept_run):
        assert (kept.organizationId, kept.teamId, kept.visibility) == (
            outsider_org,
            outsider_team,
            prisma.enums.ResourceVisibility.PRIVATE,
        )
    await erase_account_rows(outsider)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_leaving_members_workflow_granted_outside_stays_theirs_with_the_grant(
    server: SpinTestServer, outside_services: AsyncMock
):
    """A suspended member of a team organization that goes with the account
    granted a workflow there to someone outside the organization, and to one
    of its teams. The grant to the outsider is a use outside: the workflow
    stays the member's, moved to their own personal organization and default
    team, and the grant goes with it. The grant to the team goes with the
    organization."""
    user_id, member_id, outsider = await _account(), await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    team = await _team(org, user_id, member_id)
    graph = await _agent(member_id, org, team)
    to_outsider, _ = [
        await prisma.models.AgentGraphGrant.prisma().create(
            data={
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "principalType": principal_type,
                "principalId": principal_id,
                "organizationId": org,
                "createdByUserId": member_id,
            }
        )
        for principal_type, principal_id in (
            (prisma.enums.GrantPrincipalType.USER, outsider),
            (prisma.enums.GrantPrincipalType.TEAM, team),
        )
    ]
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)

    report = await routine.erase_account(user_id, dry_run=False)

    assert report.complete, report
    member_home, member_team = await tenancy_for_new_row(member_id, None)
    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (kept.userId, kept.organizationId, kept.teamId) == (
        member_id,
        member_home,
        member_team,
    )
    grants = await prisma.models.AgentGraphGrant.prisma().find_many(
        where={"agentGraphId": graph.id}
    )
    assert [(g.id, g.principalId, g.organizationId) for g in grants] == [
        (to_outsider.id, outsider, member_home)
    ]
    assert await _pointing_at(org) == {}
    for account in (outsider, member_id):
        await erase_account_rows(account)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_leaving_members_oauth_app_others_use_stays_theirs(
    server: SpinTestServer, outside_services: AsyncMock
):
    """A suspended member of a team organization that goes with the account
    registered OAuth apps there. One another account holds a live grant to
    stays the member's, moved to their own personal organization with that
    grant, rather than given to the account and deleted with it; the member's
    own tokens and authorization codes for it, issued for the organization
    that goes, are revoked and deleted, so it acts in the personal
    organization only after a fresh consent. One only they use goes with
    their part, as their removal would take it. Preflight refuses only for
    the account's own apps others use, so neither stops the erasure."""
    user_id, member_id, outsider = await _account(), await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    team = await _team(org, user_id, member_id)
    used, own = await _oauth_app(member_id), await _oauth_app(member_id)
    await prisma.models.OAuthApplication.prisma().update_many(
        where={"id": {"in": [used, own]}},
        data={"organizationId": org, "teamIdRestriction": team},
    )
    await _grant(used, outsider)
    await _grant(own, member_id)
    await _grant(used, member_id)
    own_access = await create_access_token(
        used, member_id, [prisma.enums.APIKeyPermission.EXECUTE_GRAPH]
    )
    await prisma.models.OAuthAuthorizationCode.prisma().create(
        data={
            "code": f"deletion-{uuid.uuid4()}",
            "expiresAt": datetime.now(UTC) + timedelta(minutes=10),
            "applicationId": used,
            "userId": member_id,
            "scopes": [prisma.enums.APIKeyPermission.EXECUTE_GRAPH],
            "redirectUri": "https://example.com/callback",
        }
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)
    assert await _blocker_names(user_id) == []

    report = await routine.erase_account(user_id, dry_run=False)

    assert report.complete, report
    member_home, _ = await tenancy_for_new_row(member_id, None)
    apps = await prisma.models.OAuthApplication.prisma().find_many(
        where={"id": {"in": [used, own]}}
    )
    assert [(a.id, a.ownerId, a.organizationId, a.teamIdRestriction) for a in apps] == [
        (used, member_id, member_home, None)
    ]
    assert await prisma.models.OAuthRefreshToken.prisma().count(
        where={"applicationId": used, "userId": outsider, "revokedAt": None}
    )
    members_refresh = await prisma.models.OAuthRefreshToken.prisma().find_many(
        where={"applicationId": used, "userId": member_id}
    )
    assert [
        (t.revokedAt is None, t.familyRevokedAt is None) for t in members_refresh
    ] == [(False, False)]
    members_access = await prisma.models.OAuthAccessToken.prisma().find_unique_or_raise(
        where={"id": own_access.id}
    )
    assert members_access.revokedAt is not None
    assert not await prisma.models.OAuthAuthorizationCode.prisma().count(
        where={"applicationId": used}
    )
    for account in (outsider, member_id):
        await erase_account_rows(account)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_moved_oauth_apps_tokens_act_only_for_the_member_who_registered_it(
    server: SpinTestServer, outside_services: AsyncMock
):
    """What the tokens of a suspended member's OAuth app do when erasure moves
    the app to the member's personal organization. An app's tokens act in its
    organization, for active members there only
    (`api/external/middleware._refuse_former_member`). An outsider's token is
    refused while the app is in the organization the account is alone in,
    and still refused after the move. The member's own token, refused while
    they are suspended there, is revoked by the move: it was issued for the
    organization that goes, so acting in their personal organization takes a
    fresh consent. The move keeps the app, and makes no token work that
    didn't before."""
    user_id, member_id, outsider = await _account(), await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    identity = [prisma.enums.APIKeyPermission.IDENTITY]
    app = await prisma.models.OAuthApplication.prisma().create(
        data={
            "name": "Member's app",
            "clientId": f"deletion-{uuid.uuid4()}",
            "clientSecret": "hash",
            "clientSecretSalt": "salt",
            "redirectUris": ["https://example.com/callback"],
            "scopes": identity,
            "ownerId": member_id,
            "organizationId": org,
        }
    )
    tokens = {
        holder: (await create_access_token(app.id, holder, identity)).token
        for holder in (outsider, member_id)
    }
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )
    assert await close_account(user_id, prisma.enums.AccountDeletionSource.EMAIL)
    await _past_the_14_days(user_id)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=external_api), base_url="http://test"
    ) as client:

        async def statuses() -> dict[str, int]:
            return {
                holder: (
                    await client.get(
                        "/v1/me",
                        headers={"Authorization": f"Bearer {token.get_secret_value()}"},
                    )
                ).status_code
                for holder, token in tokens.items()
            }

        before = await statuses()
        report = await routine.erase_account(user_id, dry_run=False)
        after = await statuses()

    assert report.complete, report
    member_home, _ = await tenancy_for_new_row(member_id, None)
    moved = await prisma.models.OAuthApplication.prisma().find_unique_or_raise(
        where={"id": app.id}
    )
    assert (moved.ownerId, moved.organizationId) == (member_id, member_home)
    assert before == {outsider: 403, member_id: 403}
    assert after == {outsider: 403, member_id: 401}
    for account in (outsider, member_id):
        await erase_account_rows(account)


@pytest.mark.parametrize("first", ["the workflow's maker", "the sub-workflow's maker"])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_kept_workflow_keeps_the_sub_workflow_another_member_made(
    server: SpinTestServer, first: str
):
    """Two suspended members of an organization that goes with the account:
    one's workflow, which someone outside uses, runs the other's as a
    sub-workflow. Both stay their makers', each moved to the maker's own
    personal organization and default team, whichever member's part is
    cleared first: the sub-workflow isn't deleted from under the workflow
    that runs it."""
    # Memberships are taken in ID order.
    first_id, second_id = sorted([await _account(), await _account()])
    runner, maker = (
        (first_id, second_id)
        if first == "the workflow's maker"
        else (second_id, first_id)
    )
    user_id, outsider = await _account(), await _account()
    org = await _org(user_id, (runner, "ACTIVE"), (maker, "ACTIVE"))
    team = await _team(org, user_id, runner, maker)
    sub = await _agent(maker, org, team)
    top = await prisma.models.AgentGraph.prisma().create(
        data={
            "userId": runner,
            "organizationId": org,
            "teamId": team,
            "name": "Runs another member's workflow",
            "Nodes": {
                "create": [
                    {
                        "agentBlockId": AgentExecutorBlock().id,
                        "constantInput": SafeJson(
                            {"graph_id": sub.id, "graph_version": sub.version}
                        ),
                    }
                ]
            },
        }
    )
    outsider_org, outsider_team = await tenancy_for_new_row(outsider, None)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": outsider,
            "organizationId": outsider_org,
            "teamId": outsider_team,
            "agentGraphId": top.id,
            "agentGraphVersion": top.version,
        }
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": {"in": [runner, maker]}},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )

    report = await clear_other_members(await load_subject(user_id), dry_run=False)

    assert report.counts["agents_handed_over"] == 2
    for graph, owner in ((top, runner), (sub, maker)):
        home, home_team = await tenancy_for_new_row(owner, None)
        kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
            where={"id": graph.id}
        )
        assert (kept.userId, kept.organizationId, kept.teamId) == (
            owner,
            home,
            home_team,
        )
    # The outsider's entry first: it holds the workflow (RESTRICT).
    for account in (outsider, user_id, runner, maker):
        await erase_account_rows(account)


# Where a member suspended when the erasure loaded the account is active
# again, in the order the step that clears the other members' parts gets
# there.
_ACTIVE_AGAIN_AT = [
    "before the step",
    "before their runs stop",
    "after the work stops",
    "after the holders go",
    "after the hand-over",
    "after the apps move",
    "after their memory goes",
    "after their files go",
    "after their runs go",
]
# What the step has just done at a point after the work stops: the test wraps
# it, and the member is active again as it returns.
_RIGHT_AFTER = {
    "after the holders go": (other_members, "_delete_holders"),
    "after the hand-over": (other_members, "hand_over_from_leaving_org"),
    "after the apps move": (other_members, "_keep_apps_others_use"),
    "after their memory goes": (org_segment, "_delete_memory"),
    "after their files go": (org_segment, "_delete_stored_files"),
    "after their runs go": (org_segment, "_delete_runs"),
}


@pytest.mark.parametrize("when", _ACTIVE_AGAIN_AT)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_member_active_again_mid_erasure_stops_it_before_the_next_change(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, when: str
):
    """A member suspended when the erasure loaded the account is active again
    at one point of the step that clears the other members' parts. The step
    stops before its next change: what it did before that point is done,
    and nothing after it is. The first member's part has a workflow someone
    outside uses, to hand over, an OAuth app someone outside holds a grant
    to, to move, their memory (its store stood in for), and a run and a
    workflow only they use, to delete; the returning member's library entry
    holds the first workflow. The next run finds the organization no longer
    goes with the account."""
    # The member's part is cleared before the returning member's: memberships
    # are taken in ID order.
    member_id, returning_id = sorted([await _account(), await _account()])
    user_id, outsider = await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"), (returning_id, "ACTIVE"))
    team = await _team(org, user_id, member_id, returning_id)
    used = await _agent(member_id, org, team)
    unused = await _agent(member_id, org, team)
    tenancy = {"organizationId": org, "teamId": team}
    entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": returning_id,
            "agentGraphId": used.id,
            "agentGraphVersion": used.version,
            **tenancy,
        }
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": unused.id,
            "agentGraphVersion": unused.version,
            "userId": member_id,
            **tenancy,
        }
    )
    app = await _oauth_app(member_id)
    await prisma.models.OAuthApplication.prisma().update(
        where={"id": app}, data={"organizationId": org}
    )
    await _grant(app, outsider)
    outsider_org, outsider_team = await tenancy_for_new_row(outsider, None)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": outsider,
            "organizationId": outsider_org,
            "teamId": outsider_team,
            "agentGraphId": used.id,
            "agentGraphVersion": used.version,
        }
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": {"in": [member_id, returning_id]}},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )
    subject = await load_subject(user_id)
    assert org in subject.sole_org_ids

    async def come_back() -> None:
        await prisma.models.OrgMember.prisma().update_many(
            where={"orgId": org, "userId": returning_id},
            data={"status": prisma.enums.OrgMemberStatus.ACTIVE},
        )

    memory = AsyncMock(return_value=0)
    work_stopped: list[str] = []
    runs_stopped: list[str] = []
    file_deletions: list[str] = []
    delete_stored_files = org_segment._delete_stored_files

    async def stop_work(member: str, org_id: str, team_id: str | None = None):
        work_stopped.append(member)
        if when == "before their runs stop" and member == member_id:
            await come_back()

    async def stop_runs(org_id: str, member: str, team_id: str | None = None):
        runs_stopped.append(member)
        if when == "after the work stops" and member == returning_id:
            await come_back()

    async def delete_files(member: str, *args: object, **kwargs: object) -> int:
        file_deletions.append(member)
        return await delete_stored_files(member, *args, **kwargs)

    monkeypatch.setattr(other_members, "stop_member_work_in_org", stop_work)
    monkeypatch.setattr(other_members, "stop_member_runs", stop_runs)
    monkeypatch.setattr(org_segment, "_delete_memory", memory)
    monkeypatch.setattr(org_segment, "_delete_stored_files", delete_files)
    if when in _RIGHT_AFTER:
        module, name = _RIGHT_AFTER[when]
        done = getattr(module, name)

        async def then_back(*args: object, **kwargs: object) -> object:
            result = await done(*args, **kwargs)
            await come_back()
            return result

        monkeypatch.setattr(module, name, then_back)
    if when == "before the step":
        await come_back()

    with pytest.raises(MemberActiveAgainError):
        await clear_other_members(subject, dry_run=False)

    def reached(point: str) -> bool:
        return _ACTIVE_AGAIN_AT.index(when) >= _ACTIVE_AGAIN_AT.index(point)

    both = [member_id, returning_id]
    assert work_stopped == (
        both
        if reached("after the work stops")
        else [member_id] if reached("before their runs stop") else []
    )
    assert runs_stopped == (both if reached("after the work stops") else [])
    assert await prisma.models.LibraryAgent.prisma().count(where={"id": entry.id}) == (
        0 if reached("after the holders go") else 1
    )
    member_home, member_team = await tenancy_for_new_row(member_id, None)
    workflow = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": used.id}
    )
    assert (workflow.organizationId, workflow.teamId) == (
        (member_home, member_team) if reached("after the hand-over") else (org, team)
    )
    kept_app = await prisma.models.OAuthApplication.prisma().find_unique_or_raise(
        where={"id": app}
    )
    assert kept_app.organizationId == (
        member_home if reached("after the apps move") else org
    )
    assert memory.await_count == (1 if reached("after their memory goes") else 0)
    assert file_deletions == ([member_id] if reached("after their files go") else [])
    assert await prisma.models.AgentGraphExecution.prisma().count(
        where={"id": run.id}
    ) == (0 if reached("after their runs go") else 1)
    assert await prisma.models.AgentGraph.prisma().count(where={"id": unused.id})
    assert org not in (await load_subject(user_id)).sole_org_ids
    # The library entries first: they hold the workflow (RESTRICT).
    for account in (outsider, returning_id, user_id, member_id):
        await erase_account_rows(account)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_member_active_again_before_the_transfer_stops_it(
    server: SpinTestServer,
):
    """The account's own workflow in an organization that goes with it, which
    someone outside uses, would go to the "deleted user" account. A member
    there active again by then stops the transfer before it moves anything:
    the workflow stays the account's, in the organization."""
    user_id, member_id, outsider = await _account(), await _account(), await _account()
    org = await _org(user_id, (member_id, "SUSPENDED"))
    team = await _team(org, user_id)
    graph = await _agent(user_id, org, team)
    outsider_org, outsider_team = await tenancy_for_new_row(outsider, None)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": outsider,
            "organizationId": outsider_org,
            "teamId": outsider_team,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
        }
    )
    subject = await load_subject(user_id)
    plan = await plan_transfer(user_id, leaving=subject.sole_org_ids)
    subject.shared_graph_ids = plan.graph_ids
    subject.kept_listing_ids = plan.listing_ids
    assert graph.id in subject.shared_graph_ids
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.ACTIVE},
    )

    with pytest.raises(MemberActiveAgainError):
        await shared_agents.transfer_shared_agents(subject, dry_run=False)

    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (kept.userId, kept.organizationId) == (user_id, org)
    # The outsider's entry first: it holds the workflow (RESTRICT).
    for account in (outsider, user_id, member_id):
        await erase_account_rows(account)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_member_active_again_before_the_organization_goes_stops_it(
    server: SpinTestServer,
):
    """A suspended member's part is cleared, and they are active again before
    the database step deletes the organization: the step stops before it
    deletes anything, the account and the organization included, and the
    next run finds the organization no longer goes with the account."""
    user_id, member_id = await _account(), await _account()
    org = await _org(user_id, (member_id, "SUSPENDED"))
    subject = await load_subject(user_id)
    assert org in subject.sole_org_ids
    await clear_other_members(subject, dry_run=False)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.ACTIVE},
    )

    with pytest.raises(MemberActiveAgainError):
        await delete_rows(subject, dry_run=False)

    assert await prisma.models.User.prisma().count(where={"id": user_id})
    assert await prisma.models.Organization.prisma().count(where={"id": org})
    assert org not in (await load_subject(user_id)).sole_org_ids
    for account in (user_id, member_id):
        await erase_account_rows(account)


@pytest.mark.asyncio(loop_scope="session")
async def test_erasure_takes_a_members_lock_before_their_organizations(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """A change to someone's membership takes their lock, then their
    organization's (`lock_org_member_tenancy_change`), and deleting the
    organization deletes their membership, which takes their lock again. So
    erasure's hold on an organization that goes with the account takes each
    member's lock first: while a change holds a suspended member's, the hold
    waits for it with the organization's lock still free. Taking that first,
    it would wait for the change as the change waited for it."""
    # Waits the change's own bound, not 5 s, so a slow runner can't end it.
    monkeypatch.setattr(
        "backend.data.tenancy.CHANGE_LOCK_TIMEOUT", timedelta(seconds=60)
    )
    user_id, member_id = await _account(), await _account()
    org = await _org(user_id, (member_id, "SUSPENDED"))
    subject = await load_subject(user_id)
    holding: asyncio.Task[None] | None = None
    try:
        async with transaction() as change:
            await change.execute_raw(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                f"tenancy:org-user:{org}:{member_id}",
            )
            holding = asyncio.create_task(check_sole_orgs(subject))
            waits = await _waits_for_an_advisory_lock(
                holding, held_by=await _backend_pid(change)
            )
            org_lock_free = await query_raw_with_schema(
                "SELECT pg_try_advisory_xact_lock(hashtextextended($1, 0)) AS free",
                f"tenancy:org:{org}",
            )
    finally:
        if holding is not None:
            await holding
    assert waits and org_lock_free[0]["free"]
    for account in (user_id, member_id):
        await erase_account_rows(account)


async def _waits_for_an_advisory_lock(
    task: asyncio.Task[None], *, held_by: int
) -> bool:
    """Whether *task* comes to wait for an advisory lock the transaction of
    backend *held_by* holds, rather than finishing. Fails the test after 30 s
    rather than hanging."""
    async with asyncio.timeout(30):
        while not task.done():
            if await query_raw_with_schema(
                "SELECT 1 FROM pg_locks l WHERE l.locktype = 'advisory'"
                " AND NOT l.granted AND $1::int = ANY(pg_blocking_pids(l.pid))",
                held_by,
            ):
                return True
            await asyncio.sleep(0.05)
    return False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_dry_run_of_other_members_counts_their_part_and_changes_nothing(
    server: SpinTestServer,
):
    """A dry run counts each inactive member's part of the organizations that
    go with the account, says that the later steps count before those parts
    are cleared, and changes nothing: not their work, nor what holds their
    workflow inside the organization."""
    user_id, member_id = await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    team = await _team(org, user_id, member_id)
    work = await _team_work(member_id, org, team)
    held = await prisma.models.AgentGraph.prisma().create(
        data={"userId": member_id, "name": "Held inside", "organizationId": org}
    )
    work |= {"held inside": ("AgentGraph", held.id)}
    work |= await _held_inside(held, team, account=user_id, member=member_id)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org, "userId": member_id},
        data={"status": prisma.enums.OrgMemberStatus.SUSPENDED},
    )

    report = await clear_other_members(await load_subject(user_id), dry_run=True)

    assert (report.status, report.counts) == (
        StepStatus.WOULD_DO,
        {"other_members": 1},
    )
    assert report.note
    assert await _still_there(work) == set(work)
    for account in (user_id, member_id):
        await erase_account_rows(account)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_transfer_committing_during_a_members_handover_keeps_its_org(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """A leaving member's hand-over reads their workflows someone outside uses
    and their listings of them, then moves them. A transfer both orgs approved
    that commits in between, taking the workflow and its listing to another
    org and owner, stands: the move takes only what is still in the org being
    left, and the listings only what is still the member's."""
    user_id, member_id = await _account(), await _account()
    outsider, receiver = await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    receiving_org = await _org(receiver)
    graph = await prisma.models.AgentGraph.prisma().create(
        data={"userId": member_id, "name": "Used outside", "organizationId": org}
    )
    await _listing(member_id, graph, org_id=org)
    listing = await prisma.models.StoreListing.prisma().find_unique_or_raise(
        where={"agentGraphId": graph.id}
    )
    outsider_org, outsider_team = await tenancy_for_new_row(outsider, None)
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": outsider,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": outsider_org,
            "teamId": outsider_team,
        }
    )
    home = shared_agents.personal_org_tenancy

    async def transfer_then_home(user: str) -> tuple[str, str | None]:
        # Called after the IDs are read and before the move: the transfer
        # commits here.
        async with transaction() as tx:
            assert await _move_workflow_and_listing(
                graph.id, listing.id, org, receiving_org, receiver, db=tx
            )
        return await home(user)

    monkeypatch.setattr(shared_agents, "personal_org_tenancy", transfer_then_home)

    plan = await hand_over_from_leaving_org(member_id, org)

    assert (plan.graph_ids, plan.listing_ids) == ([graph.id], [listing.id])
    workflow = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (workflow.userId, workflow.organizationId) == (receiver, receiving_org)
    after = await prisma.models.StoreListing.prisma().find_unique_or_raise(
        where={"id": listing.id}
    )
    assert (after.owningUserId, after.owningOrgId) == (receiver, receiving_org)
    await prisma.models.StoreListing.prisma().delete_many(where={"id": listing.id})
    # The outsider's entry first: it holds the workflow (ON DELETE RESTRICT).
    for account in (outsider, receiver, user_id, member_id):
        await erase_account_rows(account)


@pytest.mark.parametrize(
    ("use", "goes_over"),
    [
        ("a library entry elsewhere", True),
        ("a preset elsewhere", True),
        ("a run elsewhere", True),
        ("an expert elsewhere", True),
        ("a grant to someone outside", True),
        ("a grant to a team of the org", False),
        ("a grant to a member of the org", False),
        ("their own listing", False),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_leaving_members_workflow_goes_over_only_for_a_use_outside(
    server: SpinTestServer, use: str, goes_over: bool
):
    """A member's workflow in an organization they leave with it goes over to
    their own personal organization when something outside it uses the
    workflow: an entry, a preset or a run in another organization, an expert
    there, or a grant to someone outside. A grant to a team or a member of the
    organization, or their own listing of it, isn't such a use: those go with
    the organization."""
    user_id, member_id, outsider = await _account(), await _account(), await _account()
    org = await _org(user_id, (member_id, "ACTIVE"))
    team = await _team(org, user_id, member_id)
    graph = await prisma.models.AgentGraph.prisma().create(
        data={"userId": member_id, "name": "Maybe used", "organizationId": org}
    )
    await _a_use(use, graph, team, member=member_id, outsider=outsider, account=user_id)

    plan = await hand_over_from_leaving_org(member_id, org)

    assert plan.graph_ids == ([graph.id] if goes_over else [])
    workflow = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    member_home, _ = await tenancy_for_new_row(member_id, None)
    assert workflow.organizationId == (member_home if goes_over else org)
    # The outsider's uses first: they hold the workflow (ON DELETE RESTRICT).
    for account in (outsider, user_id, member_id):
        await erase_account_rows(account)


async def _a_use(
    use: str,
    graph: prisma.models.AgentGraph,
    team_id: str,
    *,
    member: str,
    outsider: str,
    account: str,
) -> None:
    """One use of *graph*, a workflow of *member*'s in *team_id*'s org."""
    org_id = graph.organizationId
    elsewhere_org, elsewhere_team = await tenancy_for_new_row(outsider, None)
    elsewhere = {"organizationId": elsewhere_org, "teamId": elsewhere_team}
    of_graph = {"agentGraphId": graph.id, "agentGraphVersion": graph.version}
    if use == "a library entry elsewhere":
        await prisma.models.LibraryAgent.prisma().create(
            data={"userId": outsider, **elsewhere, **of_graph}
        )
    elif use == "a preset elsewhere":
        await prisma.models.AgentPreset.prisma().create(
            data={
                "name": "Elsewhere",
                "description": "",
                "userId": outsider,
                **elsewhere,
                **of_graph,
            }
        )
    elif use == "a run elsewhere":
        await prisma.models.AgentGraphExecution.prisma().create(
            data={"userId": outsider, **elsewhere, **of_graph}
        )
    elif use == "an expert elsewhere":
        version_id = await _listing(member, graph, org_id=org_id)
        expert = await prisma.models.Expert.prisma().create(
            data={
                "ownerUserId": outsider,
                "name": "Elsewhere",
                "role": "Elsewhere",
                "identity": "Private",
                **elsewhere,
            }
        )
        await prisma.models.ExpertWorkflow.prisma().create(
            data={"expertId": expert.id, "storeListingVersionId": version_id}
        )
    elif use == "their own listing":
        await _listing(member, graph, org_id=org_id)
    else:
        to_team = use == "a grant to a team of the org"
        principal = {
            "a grant to a team of the org": team_id,
            "a grant to a member of the org": account,
        }.get(use, outsider)
        await prisma.models.AgentGraphGrant.prisma().create(
            data={
                "principalType": (
                    prisma.enums.GrantPrincipalType.TEAM
                    if to_team
                    else prisma.enums.GrantPrincipalType.USER
                ),
                "principalId": principal,
                "organizationId": org_id,
                "createdByUserId": account,
                **of_graph,
            }
        )
