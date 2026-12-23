"""The account's cloud computers, paused ones included, end with it."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data.account_erasure import computers
from backend.data.account_erasure.models import StepStatus, Subject
from backend.util.sandbox_metadata import SandboxMetadata

USER_ID = "3f0b8c1e-4c2a-4f7e-9a51-0c6f2d8e1a77"
SUBJECT = Subject(user_id=USER_ID, email="sam@example.com")


class Boxes:
    """E2B's list, in pages of two, filtered by the metadata asked for."""

    def __init__(self, stamped: dict[str, dict[str, str]]) -> None:
        self.stamped = stamped
        self.kill = AsyncMock(return_value=True)

    def list(self, *, query, api_key):
        ids = [
            box
            for box, metadata in self.stamped.items()
            if query.metadata.items() <= metadata.items()
        ]
        pages = MagicMock(has_next=True)

        async def next_items():
            page = [SimpleNamespace(sandbox_id=box) for box in ids[:2]]
            del ids[:2]
            pages.has_next = bool(ids)
            return page

        pages.next_items = next_items
        return pages


def _box(user_id: str, owner: str) -> dict[str, str]:
    return SandboxMetadata.for_copilot(owner, "shell", user_id=user_id).as_e2b()


@pytest.fixture
def boxes(monkeypatch) -> Boxes:
    made = Boxes(
        {
            "chat": _box(USER_ID, "session:a"),
            "expert": _box(USER_ID, "expert:b"),
            "another chat": _box(USER_ID, "session:c"),
            "somebody else's": _box("other", "session:d"),
        }
    )
    monkeypatch.setattr(computers, "AsyncSandbox", made)
    _keys(monkeypatch, "key")
    return made


def _keys(monkeypatch, key: str) -> None:
    monkeypatch.setattr(computers, "ChatConfig", lambda: MagicMock(e2b_api_key=key))
    monkeypatch.setattr(
        computers, "Settings", lambda: MagicMock(secrets=MagicMock(e2b_api_key=key))
    )


@pytest.mark.asyncio
async def test_every_page_of_the_accounts_own_ends(boxes: Boxes):
    report = await computers.end_computers(SUBJECT, dry_run=False)

    assert report.status == StepStatus.DONE and report.counts == {"computers": 3}
    ended = {call.args[0] for call in boxes.kill.await_args_list}
    assert ended == {"chat", "expert", "another chat"}


@pytest.mark.asyncio
async def test_a_dry_run_only_counts_them(boxes: Boxes):
    report = await computers.end_computers(SUBJECT, dry_run=True)

    assert report.status == StepStatus.WOULD_DO and report.counts == {"computers": 3}
    boxes.kill.assert_not_awaited()


@pytest.mark.asyncio
async def test_one_that_cant_be_ended_fails_the_step(boxes: Boxes):
    boxes.kill.side_effect = RuntimeError("no answer")

    with pytest.raises(RuntimeError):
        await computers.end_computers(SUBJECT, dry_run=False)


@pytest.mark.asyncio
async def test_skipped_without_a_key(boxes: Boxes, monkeypatch):
    _keys(monkeypatch, "")

    report = await computers.end_computers(SUBJECT, dry_run=False)

    assert report.status == StepStatus.SKIPPED
