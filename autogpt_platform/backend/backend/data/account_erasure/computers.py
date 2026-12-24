"""The account's cloud computers at E2B: the ones its chats and experts work
on, and the ones its workflows' steps leave open. One that isn't in use is
paused, with what is on it, and stays until it is ended."""

import asyncio

from e2b import (
    AsyncSandbox,
    AsyncSandboxPaginator,
    NotFoundException,
    SandboxException,
    SandboxInfo,
    SandboxQuery,
    SandboxState,
)

from backend.copilot.config import ChatConfig
from backend.copilot.tools.e2b_sandbox import (
    SandboxOwner,
    forget_ended_box,
    recorded_boxes,
)
from backend.data.account_erasure.models import StepReport, StepStatus, Subject
from backend.data.db import query_raw_with_schema
from backend.util.sandbox_metadata import (
    METADATA_PREFIX,
    SERVICE,
    SERVICE_FIELD,
    SandboxMetadata,
    deployment_env,
)
from backend.util.settings import Settings

_CALL_TIMEOUT_SECONDS = 30


async def end_computers(subject: Subject, *, dry_run: bool) -> StepReport:
    """End every computer this deployment made for the account, by the user ID
    stamped on each (`util/sandbox_metadata.py`), running or paused. One that
    can't be listed or ended fails the step, and a later run goes on from there.
    It also ends the one on record for a chat or an expert of the account's that
    somebody else's turn made.

    A stack with no E2B key has none to end. Skipped only when it still has one
    of the account's on record, from a time when it had a key; or when it has a
    key and one on record that E2B doesn't find, nor any other chat's or expert's
    of this deployment: it says "not found" alike of one that ended and of another
    team's. Those it did find have ended by then.

    Two installations with one E2B key and the same `APP_ENV` count as the same
    deployment here. If one runs on a copy of the other's database, erasing an
    account in either ends that person's computers in both."""
    if not subject.user_id:
        raise ValueError("Ending an account's computers needs its user ID")
    keys = sorted({ChatConfig().e2b_api_key or "", Settings().secrets.e2b_api_key})
    keys = [key for key in keys if key]
    if not keys:
        return await _without_a_key(subject, dry_run=dry_run)
    # By id: two keys of one E2B team list the same computers.
    found: dict[str, tuple[SandboxInfo, str]] = {}
    for key in keys:
        for computer in await _computers_of(subject.user_id, key):
            found.setdefault(computer.sandbox_id, (computer, key))
    recorded = await recorded_boxes(await _owners(subject))
    unknown = 0
    for box in recorded.keys() - found.keys():
        if on_record := await _on_record(box, recorded[box], keys):
            found[box] = on_record
        else:
            unknown += 1
    # Asked first: one that ends below may be the only one that shows it.
    wrong_key = bool(unknown) and not await _knows_a_chats_computer(keys)
    if not dry_run:
        for computer, key in found.values():
            await _end(computer, key)
    if wrong_key:
        return _held(
            unknown,
            "the account has cloud computers on record, and E2B knows neither them "
            "nor any other chat's or expert's of this deployment. Either the E2B key "
            "(CHAT_E2B_API_KEY or E2B_API_KEY) or APP_ENV isn't the workers', or, if "
            "both are, the computers have ended already or were made with an earlier "
            "key, of another E2B team, which may still have them: look there first",
        )
    return _report(len(found), dry_run=dry_run)


async def _end(computer: SandboxInfo, api_key: str) -> None:
    # `kill` answers False for one that is gone already, which is no error.
    await asyncio.wait_for(
        AsyncSandbox.kill(computer.sandbox_id, api_key=api_key), _CALL_TIMEOUT_SECONDS
    )
    # Doesn't fail the step: what it couldn't drop expires within 30 days, and a
    # later run wouldn't find it, as E2B no longer lists the computer.
    await forget_ended_box(computer.sandbox_id, computer.metadata)


async def _computers_of(user_id: str, api_key: str) -> list[SandboxInfo]:
    """Those E2B lists for the account, each checked by its own tags again: the
    key is shared with other deployments and products, and an ended computer
    can't be brought back. Listing never connects, so a paused one isn't woken."""
    pages = _listed({f"{METADATA_PREFIX}user": user_id}, api_key)
    found: list[SandboxInfo] = []
    while pages.has_next:
        found += await asyncio.wait_for(pages.next_items(), _CALL_TIMEOUT_SECONDS)
    return [computer for computer in found if _made_for(user_id, computer)]


def _listed(tags: dict[str, str], api_key: str) -> AsyncSandboxPaginator:
    return AsyncSandbox.list(
        query=SandboxQuery(
            metadata={
                SERVICE_FIELD: SERVICE,
                # Production and dev never end each other's.
                f"{METADATA_PREFIX}env": deployment_env(),
                **tags,
            },
            state=[SandboxState.RUNNING, SandboxState.PAUSED],
        ),
        api_key=api_key,
    )


async def _on_record(
    box: str, owner: SandboxOwner, keys: list[str]
) -> tuple[SandboxInfo, str] | None:
    """The computer this deployment made for *owner*, whoever's turn it was. None
    for one that is gone, which no key finds, and for one that is somebody else's
    by its tags, whatever the other key answers."""
    refused: SandboxException | None = None
    for key in keys:
        try:
            computer = await asyncio.wait_for(
                AsyncSandbox.get_info(box, api_key=key), _CALL_TIMEOUT_SECONDS
            )
        except NotFoundException:
            continue
        except SandboxException as e:
            # Not another team's, which is "not found" too: the other key may do.
            refused = e
            continue
        stamped = SandboxMetadata.parse(computer.metadata)
        made_for_owner = (
            stamped is not None
            and bool(stamped.env)
            and stamped.env == deployment_env()
            and stamped.owner == f"{owner.kind}:{owner.id}"
        )
        return (computer, key) if made_for_owner else None
    if refused is not None:
        raise refused
    return None


async def _knows_a_chats_computer(keys: list[str]) -> bool:
    """Whether a key finds any chat's or expert's computer of this deployment,
    anybody's. A workflow step's shows nothing: the steps can have another key."""
    for key in keys:
        pages = _listed({f"{METADATA_PREFIX}source": "copilot"}, key)
        if pages.has_next and await asyncio.wait_for(
            pages.next_items(), _CALL_TIMEOUT_SECONDS
        ):
            return True
    return False


def _made_for(user_id: str, computer: SandboxInfo) -> bool:
    stamped = SandboxMetadata.parse(computer.metadata)
    return (
        stamped is not None
        and bool(stamped.env)
        and (stamped.user, stamped.env) == (user_id, deployment_env())
    )


async def _without_a_key(subject: Subject, *, dry_run: bool) -> StepReport:
    recorded = await recorded_boxes(await _owners(subject))
    if not recorded:
        return _report(0, dry_run=dry_run)
    return _held(
        len(recorded),
        "the account has cloud computers on record, and no E2B key is set "
        "(E2B_API_KEY) to end them with",
    )


async def _owners(subject: Subject) -> list[SandboxOwner]:
    """The account's chats and experts, which each may have a computer."""
    chats = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"ChatSession" WHERE "userId" = $1',
        subject.user_id,
    )
    return [SandboxOwner(kind="session", id=chat["id"]) for chat in chats] + [
        SandboxOwner(kind="expert", id=expert) for expert in subject.expert_ids
    ]


def _held(count: int, note: str) -> StepReport:
    return StepReport(
        name="computers",
        status=StepStatus.SKIPPED,
        counts={"computers": count},
        note=note,
    )


def _report(count: int, *, dry_run: bool) -> StepReport:
    return StepReport(
        name="computers",
        status=StepStatus.WOULD_DO if dry_run else StepStatus.DONE,
        counts={"computers": count},
    )
