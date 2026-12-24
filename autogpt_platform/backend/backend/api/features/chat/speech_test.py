"""Tests for the voice-mode speech route, and the metering it must perform."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock

from backend.api.features.chat import speech as speech_routes
from backend.api.utils.exceptions import add_exception_handlers
from backend.copilot import speech as speech_module
from backend.copilot.rate_limit import RateLimitExceeded, RateLimitUnavailable
from backend.copilot.trial_cost_context import get_trial_cost_context
from backend.copilot.usage_activation_fixtures import usage_snapshot
from backend.data import entitlement
from backend.data.org_plan import OrgPlanSnapshot
from backend.util.exceptions import UserPaywalledError

_usage_snapshot = usage_snapshot

app = fastapi.FastAPI()
app.include_router(speech_routes.router)
# The route lets ValueError through to the app's global handler; without this
# the test app would 500 where production 400s.
add_exception_handlers(app)
client = fastapi.testclient.TestClient(app)

AUDIO = b"ID3-fake-mp3-bytes"


def test_speech_meters_the_synthesis_against_the_users_plan(
    record_usage: AsyncMock, test_user_id: str
) -> None:
    response = client.post(
        "/speech", json={"text": "Two sentences here.", "session_id": "sess-1"}
    )

    assert response.status_code == 200
    assert response.content == AUDIO
    assert response.headers["content-type"] == speech_module.AUDIO_MEDIA_TYPE

    kwargs = record_usage.await_args.kwargs
    assert kwargs["user_id"] == test_user_id
    assert kwargs["provider"] == "openai"
    assert kwargs["block_name_override"] == speech_module.TTS_BLOCK_NAME
    assert kwargs["chat_session_id_override"] == "sess-1"
    assert kwargs["cost_usd"] == speech_module.speech_cost_usd(
        len("Two sentences here.")
    )
    assert kwargs["extra_metadata"]["characters"] == len("Two sentences here.")
    assert kwargs["extra_metadata"]["surface"] == "voice_mode"


def test_speech_in_a_team_org_counts_in_that_orgs_counters(
    record_usage: AsyncMock, mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    """The route checks the allowance in the request's organization, so the
    synthesis is recorded there too: in a team organization, the caller's own
    counters there and not their personal trial."""
    mocker.patch.object(
        entitlement,
        "get_org_plan_snapshot",
        new=AsyncMock(
            side_effect=lambda org_id: OrgPlanSnapshot(
                org_id=org_id, exists=True, is_personal=False, is_live=True
            )
        ),
    )
    mocker.patch.object(
        entitlement,
        "org_plan_db",
        return_value=MagicMock(query_active_membership=AsyncMock(return_value=True)),
    )
    attributions = []
    record_usage.side_effect = lambda **_kwargs: attributions.append(
        get_trial_cost_context(test_user_id)
    )

    response = client.post("/speech", json={"text": "hello"})

    assert response.status_code == 200
    assert [(a.team_org_id, a.trial_id) for a in attributions] == [("test-org", None)]


def test_speech_charges_per_character(record_usage: AsyncMock) -> None:
    client.post("/speech", json={"text": "a"})
    short = record_usage.await_args.kwargs["cost_usd"]

    client.post("/speech", json={"text": "a" * 100})
    long = record_usage.await_args.kwargs["cost_usd"]

    assert long == pytest.approx(short * 100)


def test_speech_404s_when_the_flag_is_off(
    record_usage: AsyncMock, mocker: pytest_mock.MockerFixture
) -> None:
    mocker.patch.object(
        speech_routes, "is_feature_enabled", new=AsyncMock(return_value=False)
    )

    response = client.post("/speech", json={"text": "hello"})

    assert response.status_code == 404
    record_usage.assert_not_awaited()


def test_speech_refuses_a_paywalled_caller_before_spending(
    record_usage: AsyncMock, mocker: pytest_mock.MockerFixture
) -> None:
    mocker.patch.object(
        speech_routes,
        "enforce_entitlement",
        new=AsyncMock(side_effect=UserPaywalledError("no active subscription")),
    )

    response = client.post("/speech", json={"text": "hello"})

    assert response.status_code == 402
    speech_module._speech_client.assert_not_called()
    record_usage.assert_not_awaited()


def test_speech_refuses_a_caller_over_their_usage_cap(
    record_usage: AsyncMock,
    mocker: pytest_mock.MockerFixture,
    chat_blocked_events: list[dict],
) -> None:
    mocker.patch.object(
        speech_routes,
        "check_rate_limit",
        new=AsyncMock(
            side_effect=RateLimitExceeded(
                "daily", datetime.now(timezone.utc) + timedelta(hours=1)
            )
        ),
    )

    first = client.post("/speech", json={"text": "hello"})
    # A client retrying gets the same answer, but PostHog hears of it once.
    retries = [client.post("/speech", json={"text": "hello"}) for _ in range(3)]

    assert first.status_code == 429
    assert [(r.status_code, r.json()) for r in retries] == [
        (first.status_code, first.json())
    ] * 3
    speech_module._speech_client.assert_not_called()
    record_usage.assert_not_awaited()
    assert [(e["limit"], e["outcome"], e["surface"]) for e in chat_blocked_events] == [
        ("daily", "refused", "voice")
    ]


def test_speech_fails_closed_when_the_cap_cannot_be_read(
    record_usage: AsyncMock, mocker: pytest_mock.MockerFixture
) -> None:
    mocker.patch.object(
        speech_routes,
        "check_rate_limit",
        new=AsyncMock(side_effect=RateLimitUnavailable("redis down")),
    )

    response = client.post("/speech", json={"text": "hello"})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    speech_module._speech_client.assert_not_called()
    record_usage.assert_not_awaited()


def test_speech_bounds_the_session_id(record_usage: AsyncMock) -> None:
    response = client.post(
        "/speech", json={"text": "hello", "session_id": "x" * 10_000}
    )

    assert response.status_code == 422
    record_usage.assert_not_awaited()


def test_speech_applies_the_configured_delivery(record_usage: AsyncMock) -> None:
    client.post("/speech", json={"text": "Here is the answer."})

    assert (
        _last_synthesis_kwargs()["instructions"]
        == speech_module.config.voice_tts_instructions
    )


def test_speech_applies_the_configured_speed(record_usage: AsyncMock) -> None:
    client.post("/speech", json={"text": "A comma, and another, and a third."})

    assert _last_synthesis_kwargs()["speed"] == speech_module.config.voice_tts_speed


def test_speech_allows_every_voice_the_model_takes(
    record_usage: AsyncMock,
) -> None:
    # An allow-list that lags the provider's roster 400s a voice that works.
    for voice in ("marin", "cedar", "fable", "echo"):
        response = client.post("/speech", json={"text": "hello", "voice": voice})
        assert response.status_code == 200, voice


def test_speech_rejects_an_unknown_voice(record_usage: AsyncMock) -> None:
    response = client.post("/speech", json={"text": "hello", "voice": "morgan"})

    assert response.status_code == 400
    record_usage.assert_not_awaited()


def test_speech_documents_every_status_it_can_return(record_usage: AsyncMock) -> None:
    # A generated client that sees only 200/401/422 cannot tell "over your
    # usage cap" from "bad request".
    declared = set(speech_routes.router.routes[0].responses)
    assert {400, 402, 404, 429, 503} <= declared


def test_the_metering_rate_cannot_be_negative_or_non_finite() -> None:
    # An unrecordable cost is not a refusal: TTS has no token counts to fall
    # back on, so synthesis would keep running unmetered.
    import pydantic

    from backend.copilot.config import ChatConfig

    for bad in (-1.0, float("inf"), float("nan")):
        with pytest.raises(pydantic.ValidationError):
            ChatConfig(voice_tts_usd_per_1k_chars=bad)


def test_speech_rejects_blank_text(record_usage: AsyncMock) -> None:
    response = client.post("/speech", json={"text": "   "})

    assert response.status_code == 400
    record_usage.assert_not_awaited()


def test_speech_503s_without_a_configured_key(
    record_usage: AsyncMock, mocker: pytest_mock.MockerFixture
) -> None:
    mocker.patch.object(
        speech_module,
        "_speech_client",
        side_effect=speech_module.SpeechUnavailable("no key"),
    )

    response = client.post("/speech", json={"text": "hello"})

    assert response.status_code == 503
    record_usage.assert_not_awaited()


def test_speech_bounds_a_hung_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    # The client's own 600 s default, across its two retries, is half an hour of
    # silence on the path voice mode chunks to speak within a second.
    monkeypatch.setattr(speech_module.settings.secrets, "openai_internal_api_key", "")
    monkeypatch.setattr(speech_module.settings.secrets, "openai_api_key", "sk-test-key")

    timeout = speech_module._speech_client().timeout

    assert timeout == speech_module.SPEECH_TIMEOUT
    assert (timeout.read, timeout.connect) == (30.0, 5.0)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, mocker: pytest_mock.MockerFixture):
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    mocker.patch.object(
        speech_routes, "is_feature_enabled", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(
        speech_routes, "enforce_entitlement", new=AsyncMock(return_value=None)
    )
    mocker.patch.object(
        speech_routes,
        "get_global_rate_limits",
        new=AsyncMock(return_value=(1_000_000, 5_000_000, None)),
    )
    mocker.patch.object(
        speech_routes, "check_rate_limit", new=AsyncMock(return_value=None)
    )
    # The request's organization is the caller's personal one unless a test
    # says otherwise: its kind decides which counters the speech counts in.
    mocker.patch.object(
        entitlement,
        "get_org_plan_snapshot",
        new=AsyncMock(
            side_effect=lambda org_id: OrgPlanSnapshot(
                org_id=org_id, exists=True, is_personal=True, is_live=True
            )
        ),
    )
    yield
    app.dependency_overrides.clear()


def _last_synthesis_kwargs() -> dict:
    return speech_module._speech_client().audio.speech.create.await_args.kwargs


@pytest.fixture
def record_usage(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    """Stub OpenAI and capture what the route hands the copilot cost path."""
    audio_response = MagicMock()
    audio_response.aread = AsyncMock(return_value=AUDIO)
    openai_client = MagicMock()
    openai_client.audio.speech.create = AsyncMock(return_value=audio_response)
    mocker.patch.object(speech_module, "_speech_client", return_value=openai_client)

    recorder = AsyncMock(return_value=0)
    mocker.patch.object(speech_module, "persist_and_record_usage", new=recorder)
    return recorder
