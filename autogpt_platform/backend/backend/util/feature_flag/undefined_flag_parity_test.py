"""Defining the flags PostHog lacked changes none of their answers.

Twelve flags the code declares had no definition in either PostHog project,
so every read served its call-site default. ``DEFINITIONS`` are the
definitions made for them, and each reader must answer the same with the flag
undefined as with its definition loaded. A default changed at a call site
fails here until the PostHog definition is changed to match.
"""

import os
from datetime import datetime, timezone

import pytest
from posthog import Posthog

import backend.util.feature_flag as ff
import backend.util.feature_flag.posthog as ph
from backend.api.features.local_executor.gating import is_workflow_recording_enabled
from backend.copilot.config import ChatConfig
from backend.copilot.engine import resolve_use_sdk
from backend.copilot.gate import unified_approvals
from backend.copilot.tools.local_llm_router import (
    _DEFAULT_TIER_PREFERENCES,
    LocalLLMRouter,
)
from backend.copilot.tools.session_context import is_followups_feature_enabled
from backend.copilot.tools.skills import is_skills_feature_enabled
from backend.data import experiments
from backend.data.experiments import Experiment
from backend.util.feature_flag import Flag, is_feature_enabled
from backend.util.feature_flag.frontend import (
    FrontendFlag,
    _anonymous_flags,
    _defined_flags,
    evaluate_frontend_flags,
)

ON = {"groups": [{"properties": [], "rollout_percentage": 100}]}
OFF = {"groups": [{"properties": [], "rollout_percentage": 0}]}
PRICING_ARMS = ["control", "monthly-pro", "monthly-max", "yearly-pro", "yearly-max"]
OFF_EXPERIMENT = {
    **OFF,
    "multivariate": {
        "variants": [{"key": arm, "rollout_percentage": 20} for arm in PRICING_ARMS]
    },
}

# key -> (active, filters): what each flag is defined as in Prod and Dev.
DEFINITIONS = {
    Flag.COPILOT_SKILLS.value: (True, ON),
    Flag.COPILOT_UNIFIED_APPROVALS.value: (True, ON),
    Flag.COPILOT_SCHEDULED_FOLLOWUPS.value: (True, ON),
    Flag.COPILOT_SDK.value: (True, ON),
    Flag.WORKFLOW_RECORDING.value: (False, OFF),
    Flag.LOCAL_LLM_ROUTING.value: (False, OFF),
    Flag.COPILOT_VISUAL_ANSWERS.value: (False, OFF),
    Flag.CHAT_CONNECTION_UPSELL.value: (False, OFF),
    Flag.LOCAL_LLM_TIER_PREFERENCES.value: (False, OFF),
    FrontendFlag.ONBOARDING_STEP_ORDER.value: (False, OFF),
    FrontendFlag.COPILOT_STREAM_SHADOW.value: (False, OFF),
    Experiment.SUBSCRIPTION_PRICING.value: (False, OFF_EXPERIMENT),
}

USER = "8b1f6c1e-3c2d-4b5a-9e7f-0a1b2c3d4e5f"
# Every reader below runs once with the flag undefined and once defined.
STATES = ["undefined", "defined"]


def _definition(flag_id: int, key: str, active: bool, filters: dict) -> dict:
    return {"id": flag_id, "key": key, "active": active, "filters": filters}


def _client(state: str) -> Posthog:
    """A local-evaluation client whose definitions hold the twelve or not.

    Either way they hold the Local PC gate, on, so a reader behind it reaches
    its own flag, and nothing can fall through to PostHog's servers.
    """
    client = Posthog("phc-test", secret_key="phx-test", enable_local_evaluation=False)
    definitions = [_definition(1, Flag.LOCAL_PC_EXECUTOR.value, True, ON)]
    if state == "defined":
        definitions += [
            _definition(index, key, active, filters)
            for index, (key, (active, filters)) in enumerate(DEFINITIONS.items(), 2)
        ]
    client.feature_flags = definitions
    client._get_flags_decision = _no_remote_flags
    return client


def _no_remote_flags(*args, **kwargs):
    raise ConnectionError("remote /flags is unavailable in tests")


@pytest.fixture(autouse=True)
def no_env_override(monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith(("FORCE_FLAG_", "NEXT_PUBLIC_FORCE_FLAG_", "FORCE_ALL")):
            monkeypatch.delenv(name)
    monkeypatch.delenv("NEXT_PUBLIC_FORCE_ALL_FLAGS", raising=False)


@pytest.fixture
def posthog_in(mocker):
    """Serves the reads from ``_client(state)``, for a signed-in user."""
    context = ff._UserContext(
        key=USER, anonymous=False, attributes={"role": "authenticated"}
    )
    mocker.patch.object(ff, "_fetch_user_context_status", return_value=(context, True))
    mocker.patch.object(ph.settings.secrets, "posthog_api_key", "phc-test")

    def serve(state: str) -> None:
        mocker.patch.object(ph, "get_flag_client", return_value=_client(state))
        _defined_flags.cache_clear()
        _anonymous_flags.cache_clear()

    return serve


async def _both(posthog_in, read) -> list:
    answers = []
    for state in STATES:
        posthog_in(state)
        answers.append(await read())
    return answers


def test_the_definitions_cover_exactly_the_twelve():
    assert len(DEFINITIONS) == 12
    assert {active for active, _ in DEFINITIONS.values()} == {True, False}
    assert all(
        filters["groups"][0]["rollout_percentage"] == (100 if active else 0)
        for active, filters in DEFINITIONS.values()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reader",
    [is_skills_feature_enabled, is_followups_feature_enabled, unified_approvals],
    ids=["copilot-skills", "copilot-scheduled-followups", "copilot-unified-approvals"],
)
async def test_a_default_on_feature_stays_on(posthog_in, reader):
    assert await _both(posthog_in, lambda: reader(USER)) == [True, True]


@pytest.mark.asyncio
async def test_the_engine_stays_on_the_sdk(posthog_in):
    """Deployed config leaves ``use_claude_agent_sdk`` at its default, True."""
    config_default = ChatConfig.model_fields["use_claude_agent_sdk"].default

    answers = await _both(
        posthog_in,
        lambda: resolve_use_sdk(
            USER, use_claude_code_subscription=False, config_default=config_default
        ),
    )

    assert config_default is True
    assert answers == [True, True]


@pytest.mark.asyncio
async def test_workflow_recording_stays_off_behind_an_open_local_pc_gate(posthog_in):
    assert await _both(posthog_in, lambda: is_workflow_recording_enabled(USER)) == [
        False,
        False,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag",
    [Flag.LOCAL_LLM_ROUTING, Flag.COPILOT_VISUAL_ANSWERS, Flag.CHAT_CONNECTION_UPSELL],
)
async def test_a_default_off_feature_stays_off(posthog_in, flag):
    """Each call site reads its flag with the default False."""
    assert await _both(posthog_in, lambda: is_feature_enabled(flag, USER)) == [
        False,
        False,
    ]


@pytest.mark.asyncio
async def test_local_models_keep_their_default_tiers(posthog_in):
    router = LocalLLMRouter(ChatConfig())

    answers = await _both(posthog_in, lambda: router._tier_preferences(USER))

    assert answers == [_DEFAULT_TIER_PREFERENCES, _DEFAULT_TIER_PREFERENCES]


@pytest.mark.asyncio
async def test_the_browser_falls_back_to_its_defaults_both_ways(posthog_in):
    """Undefined flags are served null and defined-off ones false; the
    frontend's ``resolveFlagValue`` maps both to its default (its own test)."""
    keys = [
        FrontendFlag.ONBOARDING_STEP_ORDER,
        FrontendFlag.COPILOT_STREAM_SHADOW,
        FrontendFlag.WORKFLOW_RECORDING,
    ]

    undefined, defined = await _both(posthog_in, lambda: evaluate_frontend_flags(USER))

    assert [undefined.flags[key] for key in keys] == [None, None, None]
    assert [defined.flags[key] for key in keys] == [False, False, False]


@pytest.mark.asyncio
async def test_nobody_new_joins_the_pricing_experiment(posthog_in, mocker):
    table = mocker.patch.object(
        experiments.prisma.models.ExperimentAssignment, "prisma"
    )
    table.return_value.find_unique = mocker.AsyncMock(return_value=None)

    answers = await _both(
        posthog_in, lambda: experiments.assign(USER, Experiment.SUBSCRIPTION_PRICING)
    )

    assert answers == [None, None]


@pytest.mark.asyncio
async def test_a_stored_pricing_arm_still_serves(posthog_in, mocker):
    stored = mocker.Mock(
        experimentKey=Experiment.SUBSCRIPTION_PRICING.value,
        variant="yearly-pro",
        source="posthog",
        createdAt=datetime(2026, 11, 1, tzinfo=timezone.utc),
    )
    table = mocker.patch.object(
        experiments.prisma.models.ExperimentAssignment, "prisma"
    )
    table.return_value.find_unique = mocker.AsyncMock(return_value=stored)

    answers = await _both(
        posthog_in, lambda: experiments.assign(USER, Experiment.SUBSCRIPTION_PRICING)
    )

    assert [answer.variant for answer in answers] == ["yearly-pro", "yearly-pro"]
