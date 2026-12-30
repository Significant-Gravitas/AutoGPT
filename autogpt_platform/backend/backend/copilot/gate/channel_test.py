"""A held call's card as a linked chat channel shows it."""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from prisma.enums import ReviewStatus

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.bot.adapters.discord import config as discord_config
from backend.copilot.gate.channel import card_for
from backend.copilot.gate.check_words import CUT_SHORT, CardWords, card_words
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.references import Reference
from backend.copilot.gate.review import review_id_for, review_payload
from backend.copilot.gate.tuned_answer import TunedAnswer


def _row(tool: str, args: dict[str, Any], **kwargs: Any) -> PendingHumanReviewModel:
    review_id = review_id_for("s1", "u1", tool, args)
    return PendingHumanReviewModel(
        node_exec_id=review_id,
        node_id=review_id.split(":")[0],
        user_id="u1",
        graph_exec_id="copilot-session-s1",
        graph_id="",
        graph_version=0,
        payload=review_payload(tool, args, reason_kind="mode", **kwargs),
        instructions=tool,
        editable=False,
        status=ReviewStatus.WAITING,
        created_at=datetime(2026, 12, 9, tzinfo=UTC),
    )


_ADA = Reference(key="expert_id", entity="expert", id="exp-ada", name="Ada")


def test_a_routine_card_says_when_it_runs_in_words():
    row = _row(
        "schedule_routine",
        {
            "title": "Monday digest",
            "prompt": "Post the churn digest to #growth.",
            "crons": ["0 8 * * 1"],
            "expert_id": "exp-ada",
        },
        references=[_ADA],
    )

    text = card_for(row).text

    assert "Repeats every Monday at 8:00 AM" in text.splitlines()
    assert "0 8 * * 1" not in text
    # Never the routine's prompt: it is written for the Expert who runs it.
    assert "churn digest" not in text


def test_a_one_off_card_says_how_soon_it_runs_in_words():
    row = _row(
        "schedule_routine",
        {"title": "Check the invoices", "prompt": "Check.", "delay_seconds": 7_200},
    )

    text = card_for(row).text

    assert "Runs in 2 hours" in text.splitlines()
    assert "7200" not in text


@pytest.mark.parametrize("crons", [["not a cron"], ["*/15 * * * *"]])
def test_a_schedule_the_card_cannot_word_is_left_out(crons):
    row = _row(
        "schedule_routine",
        {"title": "Monday digest", "prompt": "Post it.", "crons": crons},
    )

    text = card_for(row).text

    assert "Repeats" not in text
    assert crons[0] not in text


def test_a_card_lists_no_setting_or_prompt():
    row = _row(
        "run_sub_session",
        {
            "prompt": "Use block:f8d2f28d-6c1e-4f0a-9b2e-3d4c5b6a7f80 to find people.",
            "title": "Find the right person at each studio",
            "wait_for_result": 280,
        },
    )

    text = card_for(row).text

    assert text.splitlines()[0] == "⏸️ **Start “Find the right person at each studio”**"
    assert "Waits up to" not in text
    assert "block:" not in text


@pytest.mark.parametrize(
    "reason, doubt, line",
    [
        (
            "I found 12 more studios that fit. Want me to include them?",
            "scope",
            "I found 12 more studios that fit. Want me to include them?",
        ),
        (
            "This posts the list in your team's channel.",
            "risk",
            "Not sure this is safe. This posts the list in your team's channel.",
        ),
        # A card written before the doubt, or by the LLM alone.
        (
            "Call posts to a channel the user never named",
            None,
            "Not sure this is safe: Call posts to a channel the user never named",
        ),
    ],
    ids=["scope", "risk", "no-doubt"],
)
def test_a_supervisor_doubt_about_scope_is_the_experts_own_question(
    reason, doubt, line
):
    row = _row("bash_exec", {"command": "ls"})
    payload = {**row.payload, "reason": reason, "reason_kind": "supervisor"}
    if doubt is None:
        payload.pop("doubt", None)
    else:
        payload["doubt"] = doubt
    text = card_for(row.model_copy(update={"payload": payload})).text

    assert line in text.splitlines()
    if doubt == "scope":
        assert "safe" not in text


def _card(words: CardWords, args: dict[str, Any]) -> Any:
    judgement = Judgement(
        allowed=False, reason="for the assistant", tuned=TunedAnswer(card=words)
    )
    return SimpleNamespace(
        payload=review_payload(
            "bash_exec", args, reason_kind="subject", judgement=judgement
        )
    )


def test_a_card_the_check_opens_says_in_a_channel_what_it_says_in_the_app():
    files = RunFiles(texts={"/home/user/ship.sh": "aws s3 cp ."})
    words = card_words(
        "within_task", answered=True, note="Uploads the build.", files=files
    )

    shown = card_for(_card(words, {}))

    assert shown.text.splitlines()[1:] == [
        "This fits what you asked, but it would be hard to undo and you didn't name it, "
        "so Otto is asking first.",
        "The check's note: “Uploads the build.”",
        "It runs code from /home/user/ship.sh, which the check read.",
    ]
    assert [option.choice for option in shown.options] == [
        "approve",
        "approve_chat",
        "judge",
        "reject",
    ]


def test_the_longest_card_still_fits_one_message():
    """One that does not is never posted, and nobody in the channel hears of the call."""
    names = [f"/home/user/{'long' * 50}/{n}.sh" for n in range(30)]
    files = RunFiles(
        texts={
            **dict.fromkeys(names, "ls"),
            **dict.fromkeys((f"no{n}" for n in names)),
        },
        unclear=names,
    )
    words = card_words("within_task", answered=True, note="word " * 500, files=files)

    shown = card_for(_card(words, {"command": "x" * 100_000}))

    assert CUT_SHORT in shown.text
    # The headline, the reason, the note, the files and that.
    _, reason, *others = shown.text.splitlines()
    assert len(others) == 3
    # However many could not be read, the reason still says what else is not known.
    assert "The check couldn't read no/home/user/long" in reason
    assert "… It isn't clear what this runs: /home/user/long" in reason
    assert len(shown.text) <= discord_config.MAX_MESSAGE_LENGTH
