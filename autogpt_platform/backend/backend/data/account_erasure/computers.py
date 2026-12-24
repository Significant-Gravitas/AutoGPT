"""The account's cloud computers at E2B: the ones its chats and experts work
on, and the ones its workflows' steps leave open. One that isn't in use is
paused, with what is on it, and stays until it is ended."""

import asyncio

from e2b import AsyncSandbox, SandboxInfo, SandboxQuery, SandboxState

from backend.copilot.config import ChatConfig
from backend.copilot.tools.e2b_sandbox import (
    SandboxOwner,
    count_recorded_boxes,
    forget_ended_box,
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

    A stack with no E2B key has none to end. Skipped only when it still has one
    of the account's on record, from a time when it had a key.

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
    if not dry_run:
        for computer, key in found.values():
            await _end(computer, key)
    return _report(len(found), dry_run=dry_run)


async def _end(computer: SandboxInfo, api_key: str) -> None:
    # `kill` answers False for one that is gone already, which is no error.
    await asyncio.wait_for(
        AsyncSandbox.kill(computer.sandbox_id, api_key=api_key), _CALL_TIMEOUT_SECONDS
    )
    await forget_ended_box(computer.sandbox_id, computer.metadata)


async def _computers_of(user_id: str, api_key: str) -> list[SandboxInfo]:
    """Those E2B lists for the account, each checked by its own tags again: the
    key is shared with other deployments and products, and an ended computer
    can't be brought back. Listing never connects, so a paused one isn't woken."""
    pages = AsyncSandbox.list(
        query=SandboxQuery(
            metadata={
                SERVICE_FIELD: SERVICE,
                # Production and dev never end each other's.
                f"{METADATA_PREFIX}env": deployment_env(),
                f"{METADATA_PREFIX}user": user_id,
            },
            state=[SandboxState.RUNNING, SandboxState.PAUSED],
        ),
        api_key=api_key,
    )
    found: list[SandboxInfo] = []
    while pages.has_next:
        found += await asyncio.wait_for(pages.next_items(), _CALL_TIMEOUT_SECONDS)
    return [computer for computer in found if _made_for(user_id, computer)]


def _made_for(user_id: str, computer: SandboxInfo) -> bool:
    stamped = SandboxMetadata.parse(computer.metadata)
    return (
        stamped is not None
        and bool(stamped.env)
        and (stamped.user, stamped.env) == (user_id, deployment_env())
    )


async def _without_a_key(subject: Subject, *, dry_run: bool) -> StepReport:
    chats = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"ChatSession" WHERE "userId" = $1',
        subject.user_id,
    )
    recorded = await count_recorded_boxes(
        [SandboxOwner(kind="session", id=chat["id"]) for chat in chats]
        + [SandboxOwner(kind="expert", id=expert) for expert in subject.expert_ids]
    )
    if not recorded:
        return _report(0, dry_run=dry_run)
    return StepReport(
        name="computers",
        status=StepStatus.SKIPPED,
        counts={"computers": recorded},
        note="the account has cloud computers on record, and no E2B key is set "
        "(E2B_API_KEY) to end them with",
    )


def _report(count: int, *, dry_run: bool) -> StepReport:
    return StepReport(
        name="computers",
        status=StepStatus.WOULD_DO if dry_run else StepStatus.DONE,
        counts={"computers": count},
    )
