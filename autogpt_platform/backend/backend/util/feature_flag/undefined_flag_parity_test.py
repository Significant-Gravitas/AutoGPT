"""Defining the flags PostHog lacked changes none of their answers.

These flags the code declares had no definition in either PostHog project,
so every read served its call-site default. ``DEFINITIONS`` are the
definitions made for them, and each reader must answer the same with the flag
undefined as with its definition loaded. A default changed at a call site
fails here until the PostHog definition is changed to match.

``chat-connection-upsell`` is defined by a draft experiment, whose flag stays
off until the experiment launches; launching it is meant to change its answer.
``workflow-recording`` (on for staff) is left out on purpose: it is created
on, which is meant to change its answer.
"""

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from posthog import Posthog

import backend.copilot.offers as offers
import backend.util.feature_flag as ff
import backend.util.feature_flag.posthog as ph
from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatSession
from backend.copilot.tools.local_llm_router import (
    _DEFAULT_TIER_PREFERENCES,
    LocalLLMRouter,
)
from backend.copilot.tools.render_ui import RENDER_UI_TOOL, render_ui_disabled_tools
from backend.util.feature_flag import Flag
from backend.util.feature_flag.frontend import (
    FrontendFlag,
    _anonymous_flags,
    _defined_flags,
    evaluate_frontend_flags,
)

ON = {"groups": [{"properties": [], "rollout_percentage": 100}]}
OFF = {"groups": [{"properties": [], "rollout_percentage": 0}]}
# The flag a draft experiment makes: the arms it will run, switched off.
DRAFT_EXPERIMENT = {
    **ON,
    "multivariate": {
        "variants": [
            {"key": "control", "rollout_percentage": 50},
            {"key": offers.UPSELL_ARM, "rollout_percentage": 50},
        ]
    },
}

# key -> (active, filters): what each flag is defined as in Prod and Dev.
DEFINITIONS = {
    Flag.LOCAL_LLM_ROUTING.value: (False, OFF),
    Flag.COPILOT_VISUAL_ANSWERS.value: (False, OFF),
    Flag.LOCAL_LLM_TIER_PREFERENCES.value: (False, OFF),
    Flag.CHAT_CONNECTION_UPSELL.value: (False, DRAFT_EXPERIMENT),
    FrontendFlag.ONBOARDING_STEP_ORDER.value: (False, OFF),
    FrontendFlag.COPILOT_STREAM_SHADOW.value: (False, OFF),
}

USER = "8b1f6c1e-3c2d-4b5a-9e7f-0a1b2c3d4e5f"
# Every reader below runs once with the flag undefined and once defined.
STATES = ["undefined", "defined"]


def _definition(flag_id: int, key: str, active: bool, filters: dict) -> dict:
    return {"id": flag_id, "key": key, "active": active, "filters": filters}


def _client(state: str) -> Posthog:
    """A local-evaluation client whose definitions hold these flags or not.

    Either way they hold one unrelated flag, as a real project's do, so the
    definitions count as loaded and nothing falls through to PostHog's servers.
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
    """Serves the reads from ``_client(state)``, for a signed-in user, and
    shuts every client it made down afterwards."""
    context = ff._UserContext(
        key=USER, anonymous=False, attributes={"role": "authenticated"}
    )
    mocker.patch.object(ff, "_fetch_user_context_status", return_value=(context, True))
    mocker.patch.object(ph.settings.secrets, "posthog_api_key", "phc-test")
    clients: list[Posthog] = []

    def serve(state: str) -> None:
        clients.append(_client(state))
        mocker.patch.object(ph, "get_flag_client", return_value=clients[-1])
        _defined_flags.cache_clear()
        _anonymous_flags.cache_clear()

    yield serve
    for client in clients:
        client.shutdown()
    _defined_flags.cache_clear()
    _anonymous_flags.cache_clear()


async def _both(posthog_in, read) -> list:
    answers = []
    for state in STATES:
        posthog_in(state)
        answers.append(await read())
    return answers


def test_every_definition_is_created_switched_off():
    assert len(DEFINITIONS) == 6
    assert not any(active for active, _ in DEFINITIONS.values())


@pytest.mark.asyncio
async def test_visual_answers_stay_hidden(posthog_in):
    session = ChatSession.new(user_id=USER, dry_run=False)

    answers = await _both(posthog_in, lambda: render_ui_disabled_tools(session))

    assert answers == [frozenset({RENDER_UI_TOOL})] * 2


@pytest.mark.asyncio
# The read reports the experiment's exposure.
@pytest.mark.usefixtures("posthog_events_dropped")
async def test_the_chatgpt_upsell_stays_hidden_until_launch(posthog_in, mocker):
    mocker.patch.object(offers, "_is_hosted", return_value=True)
    mocker.patch.object(offers, "has_codex_access", AsyncMock(return_value=False))

    answers = await _both(posthog_in, lambda: offers._locked_codex_offer(USER, [], {}))

    assert answers == [None, None]


@pytest.mark.asyncio
async def test_local_models_stay_unrouted(posthog_in):
    router = LocalLLMRouter(ChatConfig(local_llm_policy="always"))
    executor = SimpleNamespace(
        capability_set=frozenset({"local_llm"}), local_llm_models=["llama3.2:3b"]
    )

    answers = await _both(
        posthog_in,
        lambda: router.should_route(
            user_id=USER, mode="fast", tier="fast", executor=executor
        ),
    )

    assert answers == [None, None]


@pytest.mark.asyncio
async def test_local_models_keep_their_default_tiers(posthog_in):
    router = LocalLLMRouter(ChatConfig())

    answers = await _both(posthog_in, lambda: router._tier_preferences(USER))

    assert answers == [_DEFAULT_TIER_PREFERENCES, _DEFAULT_TIER_PREFERENCES]


@pytest.mark.asyncio
async def test_the_browser_falls_back_to_its_defaults_both_ways(posthog_in):
    """Undefined flags are served null and defined-off ones false; the
    frontend's ``resolveFlagValue`` maps both to its default (its own test)."""
    keys = [FrontendFlag.ONBOARDING_STEP_ORDER, FrontendFlag.COPILOT_STREAM_SHADOW]

    undefined, defined = await _both(posthog_in, lambda: evaluate_frontend_flags(USER))

    assert [undefined.flags[key] for key in keys] == [None, None]
    assert [defined.flags[key] for key in keys] == [False, False]
