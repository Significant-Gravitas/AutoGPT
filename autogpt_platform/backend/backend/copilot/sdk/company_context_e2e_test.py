"""What a company says about itself, in the requests the SDK engine's CLI sends.

The CLI really runs against the fake provider. The first message carries the
text; a turn that can't resume and whose history was summed up is given it
again. The CLI's own compaction is ``after_compaction_cli_test.py``'s. Skipped
where there is no CLI.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest_mock import MockerFixture

from backend.copilot import company_context
from backend.copilot import service as copilot_service
from backend.copilot.billing_e2e.ledger import PlatformLedger
from backend.copilot.billing_e2e.scenarios import SCENARIOS
from backend.copilot.billing_e2e.sdk_turns import SdkTurns
from backend.copilot.billing_e2e.thread_billing_test import _config, _session
from backend.copilot.expert_kickoff import (
    expert_kickoff_metadata,
    is_expert_kickoff_message,
)
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.chat_text_e2e_test import _RecordingProvider
from backend.copilot.sdk.cli_openrouter_compat_test import _resolve_cli_path
from backend.data.company_profile import CompanyProfile
from backend.util.prompt import CompressResult

BLOCK = "<company_context>"
SAID = "> We sell lab scales."


@pytest.fixture
def profile(mocker: MockerFixture) -> AsyncMock:
    if _resolve_cli_path() is None:
        pytest.skip("No Claude Code CLI binary available")
    read = AsyncMock(
        return_value=CompanyProfile(name="Acme", about="We sell lab scales.")
    )
    mocker.patch.object(company_context, "_read_profile", read)
    return read


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("summed_up", [False, True])
async def test_the_text_is_sent_once_and_again_when_the_start_is_gone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: AsyncMock,
    summed_up: bool,
) -> None:
    first, second = await _ask(
        tmp_path,
        monkeypatch,
        [("Write to the school.", None), ("Now the other.", None)],
        sums_up=summed_up,
    )

    assert first.count(BLOCK) == first.count(SAID) == 1
    assert second.count(BLOCK) == second.count(SAID) == 1
    # Still in the first message, or in front of the second.
    assert ("Write to the school." in second) is not summed_up


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("resumes", [False, True])
async def test_an_open_chat_is_told_of_a_new_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: AsyncMock,
    resumes: bool,
) -> None:
    acme = profile.return_value
    boats = CompanyProfile(name="Acme", about="We rent boats.")
    # The first message reads it for its own block, and then to compare.
    profile.side_effect = [acme, acme, boats]

    first, second = await _ask(
        tmp_path,
        monkeypatch,
        [("The school.", None), ("The other.", None)],
        resumes=resumes,
    )

    assert (first.count(BLOCK), first.count(SAID)) == (1, 1)
    assert (second.count(BLOCK), second.count(SAID)) == (2, 1)
    assert second.count("> We rent boats.") == 1
    assert ("Now, the user says:" in second) is not resumes


@pytest.mark.asyncio(loop_scope="function")
async def test_an_expert_hears_of_it_after_its_getting_started_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: AsyncMock
) -> None:
    """The kickoff the card answers goes out without it."""
    kickoff = expert_kickoff_metadata("expert-1")
    card, answers = await _ask(
        tmp_path,
        monkeypatch,
        [("You were just hired.", kickoff), ("Start with invoices.", None)],
    )

    assert BLOCK not in card
    assert answers.count(BLOCK) == answers.count(SAID) == 1


@pytest.mark.asyncio(loop_scope="function")
async def test_messages_sent_together_after_the_card_carry_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: AsyncMock
) -> None:
    """Two that waited while the card was written are two rows and one turn."""
    kickoff = expert_kickoff_metadata("expert-1")
    waiting = ChatMessage(role="user", content="Start with invoices.")
    card, together, later = await _ask(
        tmp_path,
        monkeypatch,
        [
            ("You were just hired.", kickoff),
            ("Then the reminders.", None),
            ("And the receipts.", None),
        ],
        rows_before={1: waiting},
    )

    assert BLOCK not in card
    assert together.count(BLOCK) == later.count(BLOCK) == 1
    assert waiting.content == "Start with invoices."


@pytest.mark.asyncio(loop_scope="function")
async def test_an_expert_is_told_again_when_only_the_card_is_still_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: AsyncMock
) -> None:
    """A summary can keep the kickoff and not the message that has the text."""
    kickoff = expert_kickoff_metadata("expert-1")
    card, answers, later = await _ask(
        tmp_path,
        monkeypatch,
        [
            ("You were just hired.", kickoff),
            ("Start with invoices.", None),
            ("And the receipts.", None),
        ],
        sums_up=True,
    )

    assert BLOCK not in card
    assert answers.count(BLOCK) == later.count(BLOCK) == 1
    assert "You were just hired." in later
    assert "Start with invoices." not in later


async def _ask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    messages: list[tuple[str, dict[str, Any] | None]],
    *,
    sums_up: bool = False,
    resumes: bool = False,
    rows_before: dict[int, ChatMessage] | None = None,
) -> list[str]:
    """What the model was sent for each of *messages*, one after the other."""
    ledger = PlatformLedger()
    ledger.install(monkeypatch)
    stores = AsyncMock(return_value=True)
    monkeypatch.setattr(
        copilot_service,
        "chat_db",
        lambda: MagicMock(update_message_content_by_sequence=stores),
    )
    [scenario] = [s for s in SCENARIOS if s.id == "sdk-openrouter"]
    async with _RecordingProvider() as provider:
        config = _config(sdk_service.config, scenario, provider)
        run_turn = _FirstMessageWritten(tmp_path, monkeypatch, provider, config)
        run_turn.sums_up = sums_up
        run_turn.resumes = resumes
        session = _session(scenario)
        session.organization_id = "org-acme"
        for turn, (text, metadata) in enumerate(messages):
            provider.turn = ledger.turn = turn
            if rows_before and turn in rows_before:
                session.messages.append(rows_before[turn])
            session.messages.append(
                ChatMessage(
                    role="user",
                    content=text,
                    metadata=metadata,
                    sequence=len(session.messages),
                )
            )
            await run_turn(session, text, new_pod=True)
            await ledger.settle()
        return [_asked(body) for _, body in provider.bodies]


class _FirstMessageWritten(SdkTurns):
    """Writes the first message as production does. Unless it *resumes*, it never
    finds the CLI's session again, so each later turn sends the history itself."""

    sums_up = False
    resumes = False

    def _stubs(self, session: ChatSession) -> dict[str, Any]:
        stubs = super()._stubs(session)
        del stubs["inject_user_context"]
        # As every first message has, which tells it is still there.
        stubs["build_session_context"] = AsyncMock(return_value="session_id: s")
        if not self.resumes:
            stubs["download_transcript"] = AsyncMock(return_value=None)
        stubs["_compress_messages"] = AsyncMock(side_effect=self._compress)
        return stubs

    async def _compress(
        self, messages: list[ChatMessage], *_: object, **__: object
    ) -> tuple[list[ChatMessage], bool, CompressResult | None]:
        if not self.sums_up:
            return messages, False, None
        summary = ChatMessage(role="assistant", content="They write to schools.")
        kickoff = [m for m in messages if is_expert_kickoff_message(m)]
        return [*kickoff, summary], True, None


def _asked(body: dict[str, Any]) -> str:
    return "\n".join(json.dumps(m) for m in body["messages"] if m["role"] == "user")
