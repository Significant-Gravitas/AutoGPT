"""The account's cloud computers at E2B: the ones its chats and experts work
on, and the ones its workflows' steps leave open. One that isn't in use is
paused, with what is on it, and stays until it is ended."""

import asyncio

from e2b import AsyncSandbox, SandboxQuery, SandboxState

from backend.copilot.config import ChatConfig
from backend.data.account_erasure.models import StepReport, StepStatus, Subject
from backend.util.sandbox_metadata import METADATA_PREFIX, SERVICE, SERVICE_FIELD
from backend.util.settings import Settings

_CALL_TIMEOUT_SECONDS = 30


async def end_computers(subject: Subject, *, dry_run: bool) -> StepReport:
    """End every computer stamped with the account's user ID
    (`util/sandbox_metadata.py`). One that can't be listed or ended fails the
    step."""
    keys = {ChatConfig().e2b_api_key, Settings().secrets.e2b_api_key} - {None, ""}
    if not keys:
        return StepReport(
            name="computers",
            status=StepStatus.SKIPPED,
            note="no E2B key on this stack (E2B_API_KEY is empty)",
        )
    count = 0
    for key in sorted(filter(None, keys)):
        found = await _computers_of(subject.user_id, key)
        count += len(found)
        if not dry_run:
            for sandbox_id in found:
                # False when it is gone already.
                await asyncio.wait_for(
                    AsyncSandbox.kill(sandbox_id, api_key=key), _CALL_TIMEOUT_SECONDS
                )
    return StepReport(
        name="computers",
        status=StepStatus.WOULD_DO if dry_run else StepStatus.DONE,
        counts={"computers": count},
    )


async def _computers_of(user_id: str, api_key: str) -> list[str]:
    """Listing never connects, so a paused one isn't woken."""
    pages = AsyncSandbox.list(
        query=SandboxQuery(
            metadata={SERVICE_FIELD: SERVICE, f"{METADATA_PREFIX}user": user_id},
            state=[SandboxState.RUNNING, SandboxState.PAUSED],
        ),
        api_key=api_key,
    )
    found: list[str] = []
    while pages.has_next:
        page = await asyncio.wait_for(pages.next_items(), _CALL_TIMEOUT_SECONDS)
        found += [info.sandbox_id for info in page]
    return found
