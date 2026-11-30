"""Self-hosted on a local model server (``CHAT_USE_LOCAL``), the brain dump's
model calls reach that server's model (#17523).

Their settings default to cloud models the server doesn't have, and it answers
those with a 404: every short answer came back "We couldn't check what you told
us just now", and the greeting and recommendations fell back to their defaults.
Each test runs a real caller over HTTP against a server that has the operator's
chat model and nothing else, unless the test gives it another.
"""

import json
import logging
from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock

import pytest
from prisma.enums import BrainDumpInputMode
from pytest_mock import MockerFixture

from backend.api.features.experts.models import Expert
from backend.api.features.onboarding_dump import (
    intro,
    quality,
    recommend,
    recommend_experts,
)
from backend.util import clients
from backend.util.local_model_test_helpers import (
    LOCAL_MODEL,
    LocalModelServer,
    local_transport,
)

# Short enough to reach the judge when one is configured.
SHORT_ANSWER = "Automate my Shopify refund emails"
TRANSCRIPT = "I sell candles on Shopify and answer refund emails in Gmail all day."
PROVIDERS = {"shopify": "Online store", "gmail": "Email"}
PICKS = {"providers": [{"provider": "shopify", "reason": "You sell on Shopify."}]}
GREETING = {
    "greeting": "You have a refunds problem, and I'm putting a team on it.",
    "prompts": [
        {"title": f"Answer refund email {i} for your Shopify store", "prompt": "Do it."}
        for i in range(5)
    ],
}
SAM = Expert(
    id="tpl-sam",
    name="Sam",
    avatar_url=None,
    role="Support",
    tagline="Sam answers your customers.",
    bio=None,
    skills=[],
    identity="",
    voice_preferences="",
    boundaries="",
    protected_soul_rules=[],
    is_template=True,
    source_template_id=None,
    is_archived=False,
    workflows=[],
)


@pytest.fixture
async def local_model() -> AsyncIterator[LocalModelServer]:
    async with local_transport() as server:
        yield server


# What ``helper_model`` has logged so far: each record's level and text.
Logged = Callable[[], list[tuple[int, str]]]


@pytest.fixture
def logged(caplog: pytest.LogCaptureFixture) -> Logged:
    caplog.set_level(logging.INFO, logger=clients.__name__)
    return lambda: [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == clients.__name__
    ]


@pytest.mark.parametrize("mode", [BrainDumpInputMode.typed, BrainDumpInputMode.voice])
async def test_default_local_quality_gate_does_not_call_a_judge(
    local_model: LocalModelServer,
    mode: BrainDumpInputMode,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(quality, "_MODEL", None)
    assert (
        await quality.check_transcript_quality("Je suis avocat", input_mode=mode)
        is None
    )
    rejected = await quality.check_transcript_quality("", input_mode=mode)
    assert rejected and rejected.error_code == quality.NO_USABLE_SPEECH
    assert local_model.models == []


@pytest.mark.parametrize(
    ("text", "mode", "usable"),
    [
        ("Vielen Dank fürs Zuschauen!", BrainDumpInputMode.voice, False),
        ("谢谢观看", BrainDumpInputMode.voice, False),
        ("谢谢观看", BrainDumpInputMode.typed, True),
        (
            "Vielen Dank fürs Zuschauen bei meiner Arbeit.",
            BrainDumpInputMode.voice,
            True,
        ),
        ("Reply:", BrainDumpInputMode.typed, False),
        ("Transcript:", BrainDumpInputMode.voice, False),
        ("undefined", BrainDumpInputMode.typed, False),
        ("uh hello hello testing", BrainDumpInputMode.voice, False),
        ("N/A", BrainDumpInputMode.typed, False),
        ("Reply: automate invoices", BrainDumpInputMode.typed, True),
    ],
)
async def test_local_quality_floor(
    local_model: LocalModelServer,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    mode: BrainDumpInputMode,
    usable: bool,
):
    monkeypatch.setattr(quality, "_MODEL", None)
    result = await quality.check_transcript_quality(text, input_mode=mode)
    if usable:
        assert result is None
    else:
        assert result and result.error_code == quality.NO_USABLE_SPEECH
    assert local_model.models == []


async def test_explicit_local_judge_can_reject_an_answer(
    local_model: LocalModelServer, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(quality, "_MODEL", LOCAL_MODEL)
    local_model.replies[LOCAL_MODEL] = '{"usable": false}'
    result = await quality.check_transcript_quality(SHORT_ANSWER)
    assert result and result.error_code == quality.INSUFFICIENT_CONTENT
    assert local_model.models == [LOCAL_MODEL]


async def test_the_greeting_is_written_by_the_local_model(
    local_model: LocalModelServer, mocker: MockerFixture
):
    mocker.patch.object(intro, "known_providers", return_value=PROVIDERS)
    mocker.patch.object(intro, "_fetch_langfuse_prompt", AsyncMock(return_value=None))
    local_model.replies[LOCAL_MODEL] = json.dumps(GREETING)

    greeting, prompts = await intro.generate_intro(TRANSCRIPT)

    assert greeting == GREETING["greeting"]
    assert [p.title for p in prompts] == [p["title"] for p in GREETING["prompts"]]
    assert local_model.models == [LOCAL_MODEL]


@pytest.mark.parametrize(
    "greeting_models, hedge_after, overlap_wait, at_once",
    [
        # Both attempts name the chat model: the backup is a second try, so it
        # waits for the first answer instead of racing it on the same server.
        (None, None, 0.0, 1),
        # Two models the operator set: the backup is the faster answer, so the
        # hedge still starts it alongside a slow first attempt. The first answer
        # waits for the backup to arrive, for up to 10 s, so a slow runner can't
        # finish it first.
        (("big-local:8b", "small-local:1b"), 0, 10.0, 2),
    ],
    ids=["one-model", "two-models"],
)
async def test_the_greeting_s_backup_races_only_a_different_model(
    local_model: LocalModelServer,
    mocker: MockerFixture,
    greeting_models: tuple[str, str] | None,
    hedge_after: int | None,
    overlap_wait: float,
    at_once: int,
):
    mocker.patch.object(intro, "_HEDGE_SECONDS", 0)
    # The hedge itself, read off the call: a backup that must not race shows
    # as None here however slowly the runner sends it.
    race = mocker.spy(intro, "race")
    mocker.patch.object(intro, "known_providers", return_value=PROVIDERS)
    mocker.patch.object(intro, "_fetch_langfuse_prompt", AsyncMock(return_value=None))
    if greeting_models:
        mocker.patch.object(intro, "_MODEL", greeting_models[0])
        mocker.patch.object(intro, "_BACKUP_MODEL", greeting_models[1])
    models = greeting_models or (LOCAL_MODEL, LOCAL_MODEL)
    # Too few tasks to use, so the backup gets its turn.
    short = json.dumps({**GREETING, "prompts": GREETING["prompts"][:2]})
    local_model.replies.update({model: short for model in models})
    local_model.overlap_wait = overlap_wait

    greeting, prompts = await intro.generate_intro(TRANSCRIPT)

    assert (greeting, prompts) == (GREETING["greeting"], intro.fallback_prompts())
    assert sorted(local_model.models) == sorted(models)
    assert race.call_args.kwargs["hedge_after"] == hedge_after
    assert local_model.most_at_once == at_once


async def test_integrations_are_picked_by_the_local_model(
    local_model: LocalModelServer, mocker: MockerFixture
):
    mocker.patch.object(recommend, "known_providers", return_value=PROVIDERS)
    local_model.replies[LOCAL_MODEL] = json.dumps(PICKS)

    picks = await recommend.generate_recommendations(TRANSCRIPT)

    assert [p.provider for p in picks] == ["shopify"]
    assert local_model.models == [LOCAL_MODEL]


async def test_the_team_is_proposed_by_the_local_model(local_model: LocalModelServer):
    local_model.replies[LOCAL_MODEL] = json.dumps(
        {
            "diagnosis": "You have a support problem.",
            "experts": [{"template_id": SAM.id, "reason": "Refunds eat your day."}],
            "raise_suggestion": None,
        }
    )

    team = await recommend_experts.generate_expert_recommendations(
        TRANSCRIPT, user_role=None, pain_points=[], templates=[SAM]
    )

    assert (team.source, team.diagnosis) == ("llm", "You have a support problem.")
    assert [expert.template_id for expert in team.experts] == [SAM.id]
    assert local_model.models == [LOCAL_MODEL]


@pytest.mark.parametrize(
    "judge_model, warnings",
    [("judge-pick:3b", 0), ("hf.co/acme/judge-GGUF:Q4_K_M", 1)],
)
async def test_a_local_model_the_operator_set_is_used_as_set(
    local_model: LocalModelServer,
    mocker: MockerFixture,
    logged: Logged,
    judge_model: str,
    warnings: int,
):
    """Only a cloud model gives way to the chat model: the judge keeps the
    operator's tag or registry path, while the recommendations, left at their
    cloud default, get the chat model. A name with a '/' but no vendor prefix
    this code knows gets one warning, in case the server lacks it."""
    mocker.patch.object(quality, "_MODEL", judge_model)
    mocker.patch.object(recommend, "known_providers", return_value=PROVIDERS)
    local_model.replies[judge_model] = '{"usable": true}'
    local_model.replies[LOCAL_MODEL] = json.dumps(PICKS)

    verdicts = [
        await quality.check_transcript_quality(
            SHORT_ANSWER, input_mode=BrainDumpInputMode.typed
        )
        for _ in range(2)
    ]
    picks = await recommend.generate_recommendations(TRANSCRIPT)

    assert verdicts == [None, None]
    assert [p.provider for p in picks] == ["shopify"]
    assert local_model.models == [judge_model, judge_model, LOCAL_MODEL]
    assert [(level, judge_model in message) for level, message in logged()] == [
        (logging.WARNING, True)
    ] * warnings


async def test_a_cloud_model_the_operator_set_gives_way_and_says_so_once(
    local_model: LocalModelServer, mocker: MockerFixture, logged: Logged
):
    mocker.patch.object(quality, "_MODEL", "openai/gpt-4o-mini")
    local_model.replies[LOCAL_MODEL] = '{"usable": true}'

    verdicts = [
        await quality.check_transcript_quality(
            SHORT_ANSWER, input_mode=BrainDumpInputMode.typed
        )
        for _ in range(2)
    ]

    assert verdicts == [None, None]
    assert local_model.models == [LOCAL_MODEL, LOCAL_MODEL]
    assert [
        (level, "openai/gpt-4o-mini" in message and LOCAL_MODEL in message)
        for level, message in logged()
    ] == [(logging.INFO, True)]
