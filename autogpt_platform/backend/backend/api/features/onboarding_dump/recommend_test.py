"""Tests for the provider-recommendation job's parsing and read path.

What matters is that hallucinated provider ids never reach storage, that a
catalog service is picked only for someone who named it, and that ``ready``
reflects the job (a null column) rather than the greeting pipeline's status.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import OnboardingBrainDump
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import recommend, service
from backend.integrations.inbox_discovery.models import DetectedTool

USER_ID = "user-1"

KNOWN = {"slack", "github", "notion", "google"}


@pytest.fixture
def model(mocker: MockerFixture) -> AsyncMock:
    """The model's completion call, answering with no picks until a test says
    otherwise (:func:`_answer`)."""
    client = MagicMock()
    client.chat.completions.create = AsyncMock()
    mocker.patch.object(recommend, "get_openai_client", return_value=client)
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    _answer(client.chat.completions.create, [])
    return client.chat.completions.create


def _answer(model: AsyncMock, picks: list[dict]) -> None:
    model.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=json.dumps({"providers": picks})),
                finish_reason="stop",
            )
        ]
    )


@pytest.mark.asyncio
async def test_generation_asks_for_no_reasoning(model: AsyncMock):
    # Haiku 5.5's adaptive thinking spent 753 of the 1000-token budget on a
    # real brain dump and the JSON came back cut off.
    _answer(model, [{"provider": "slack"}])

    picks = await recommend.generate_recommendations("We live in Slack.")

    assert [p.provider for p in picks] == ["slack"]
    assert model.await_args is not None
    assert model.await_args.kwargs["extra_body"] == {"reasoning": {"enabled": False}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transcript, named_as",
    [
        ("I ship with Shiprocket every evening.", "Shiprocket"),
        ("we use ship rocket, for courier", "Ship-Rocket"),
        ("मैं शिपरॉकेट से पार्सल भेजता हूँ", "शिपरॉकेट"),
        ("我用Shiprocket发货", "Shiprocket"),
    ],
    ids=["as-written", "spaced-out", "in-hindi", "amid-chinese"],
)
async def test_a_catalog_service_the_person_named_is_picked(
    model: AsyncMock, transcript: str, named_as: str
):
    _answer(
        model,
        [
            {
                "provider": "mcp_shiprocket",
                "named_as": named_as,
                "reason": "You ship with Shiprocket.",
            }
        ],
    )

    picks = await recommend.generate_recommendations(transcript)

    assert [(p.provider, p.reason) for p in picks] == [
        ("mcp_shiprocket", "You ship with Shiprocket.")
    ]
    assert model.await_args is not None
    prompt = model.await_args.kwargs["messages"][0]["content"]
    assert "- mcp_shiprocket: Shiprocket\n" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "named_as",
    [None, "", "...", "LawnPro", "car", 7],
    ids=["null", "empty", "no-letters", "not-said", "inside-a-word", "not-text"],
)
async def test_a_catalog_service_that_would_only_suit_the_work_is_dropped(
    model: AsyncMock, named_as: object
):
    _answer(
        model,
        [
            {"provider": "mcp_lawnpro", "named_as": named_as, "reason": "You mow."},
            # A built-in provider needs no account of its own kind, so the work
            # described is reason enough.
            {"provider": "google", "named_as": None, "reason": "You send quotes."},
        ],
    )

    picks = await recommend.generate_recommendations(
        "I run a lawn care business and send quotes all evening."
    )

    assert [p.provider for p in picks] == ["google"]


def _parse(
    data: object, known: set[str] = KNOWN
) -> list[recommend.RecommendedProvider]:
    return recommend._parse_recommendations(
        data, known=known, services=set(), transcript=""
    )


def test_parse_recommendations_drops_unknown_and_duplicate_providers():
    data = {
        "providers": [
            {"provider": "slack", "reason": "You mentioned Slack standups."},
            {"provider": "slack", "reason": "Duplicate."},
            {"provider": "made_up_tool", "reason": "Hallucinated."},
            {"provider": "github", "reason": ""},
            "not-a-dict",
            {"reason": "missing provider key"},
        ]
    }
    result = _parse(data)
    assert [r.provider for r in result] == ["slack", "github"]
    assert result[0].reason == "You mentioned Slack standups."


def test_parse_recommendations_caps_count_and_reason_length():
    known = {f"tool{i}" for i in range(10)}
    data = {
        "providers": [{"provider": f"tool{i}", "reason": "x" * 500} for i in range(10)]
    }
    result = _parse(data, known=known)
    assert len(result) == recommend.MAX_RECOMMENDATIONS
    assert all(len(r.reason) == recommend.MAX_REASON_CHARS for r in result)


def test_parse_recommendations_rejects_non_object_payloads():
    assert _parse(None) == []
    assert _parse(["slack"]) == []
    assert _parse({"providers": "slack"}) == []


def _dump(**overrides) -> OnboardingBrainDump:
    fields = {
        "userId": USER_ID,
        "recordingId": "rec-1",
        "status": BrainDumpStatus.completed,
        "inputMode": BrainDumpInputMode.voice,
        "transcript": "I live in Slack and ship on GitHub.",
        "recommendedProviders": None,
        **overrides,
    }
    return OnboardingBrainDump.model_construct(**fields)


@pytest.mark.asyncio
async def test_recommended_providers_not_ready_while_column_is_null(
    mocker: MockerFixture,
):
    # Greeting pipeline already completed — status must not flip ready.
    mocker.patch.object(service.db, "get_dump", AsyncMock(return_value=_dump()))
    response = await service.get_recommended_providers(USER_ID)
    assert response.ready is False
    assert response.providers == []


@pytest.mark.asyncio
async def test_recommended_providers_ready_once_job_wrote_result(
    mocker: MockerFixture,
):
    stored = [{"provider": "slack", "reason": "You mentioned Slack."}, {"bad": 1}]
    mocker.patch.object(
        service.db,
        "get_dump",
        AsyncMock(return_value=_dump(recommendedProviders=stored)),
    )
    response = await service.get_recommended_providers(USER_ID)
    assert response.ready is True
    assert [p.provider for p in response.providers] == ["slack"]


@pytest.mark.asyncio
async def test_recommended_providers_ready_without_transcript(
    mocker: MockerFixture,
):
    mocker.patch.object(
        service.db,
        "get_dump",
        AsyncMock(return_value=_dump(transcript=None)),
    )
    response = await service.get_recommended_providers(USER_ID)
    assert response.ready is True
    assert response.providers == []


def _detected(
    slug: str,
    *,
    native_provider: str | None = None,
    mcp_name: str | None = None,
) -> DetectedTool:
    return DetectedTool(
        slug=slug,
        display_name=slug.title(),
        category="other",
        confidence="high",
        native_provider=native_provider if native_provider is not None else slug,
        mcp_name=mcp_name,
        sources=["google"],
    )


@pytest.mark.asyncio
async def test_recommended_providers_returns_inbox_tools_when_user_skipped_interview(
    mocker: MockerFixture,
):
    mocker.patch.object(service.db, "get_dump", AsyncMock(return_value=None))
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(
            return_value=(
                SimpleNamespace(scanned_providers=["google"]),
                [
                    _detected("slack"),
                    _detected("made_up_tool"),
                    _detected("github"),
                    _detected("slack"),
                ],
            )
        ),
    )

    response = await service.get_recommended_providers(USER_ID)

    assert response.ready is True
    assert [p.provider for p in response.providers] == ["slack", "github"]
    assert all(p.source == "inbox" for p in response.providers)
    assert all(
        p.reason == service.INBOX_DETECTED_PROVIDER_REASON for p in response.providers
    )


@pytest.mark.asyncio
async def test_recommended_providers_includes_hosted_mcp_inbox_tools(
    mocker: MockerFixture,
):
    mocker.patch.object(service.db, "get_dump", AsyncMock(return_value=None))
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(
            return_value=(
                SimpleNamespace(scanned_providers=["google"]),
                [
                    DetectedTool(
                        slug="sentry",
                        display_name="Sentry",
                        category="dev",
                        confidence="high",
                        native_provider=None,
                        mcp_name="mcp_sentry",
                        sources=["google"],
                    ),
                    _detected("github"),
                ],
            )
        ),
    )

    response = await service.get_recommended_providers(USER_ID)

    assert response.ready is True
    assert [(p.provider, p.source) for p in response.providers] == [
        ("mcp_sentry", "inbox"),
        ("github", "inbox"),
    ]


@pytest.mark.asyncio
async def test_a_detected_tool_outside_known_providers_shows_without_a_connection(
    mocker: MockerFixture,
):
    # The stubbed known_providers() lacks zendesk, as the real one does where
    # Zendesk's client id and secret are unset (providers_test covers that
    # filter). A tool detected for it still shows as detected, but it never
    # becomes a recommendation or a connect button.
    mocker.patch.object(service.db, "get_dump", AsyncMock(return_value=None))
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(
            return_value=(
                SimpleNamespace(scanned_providers=["google"]),
                [_detected("zendesk"), _detected("github")],
            )
        ),
    )

    response = await service.get_recommended_providers(USER_ID)
    assert [p.provider for p in response.providers] == ["github"]

    view = await service.get_detected_tools_view(USER_ID)
    assert [(t.slug, t.provider_id) for t in view.tools] == [
        ("zendesk", None),
        ("github", "github"),
    ]


@pytest.mark.asyncio
async def test_recommended_providers_merges_stored_picks_before_inbox_tools(
    mocker: MockerFixture,
):
    stored = [{"provider": "notion", "reason": "You mentioned Notion docs."}]
    mocker.patch.object(
        service.db,
        "get_dump",
        AsyncMock(return_value=_dump(recommendedProviders=stored)),
    )
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(
            return_value=(
                SimpleNamespace(scanned_providers=["google"]),
                [_detected("notion"), _detected("slack"), _detected("github")],
            )
        ),
    )

    response = await service.get_recommended_providers(USER_ID)

    assert response.ready is True
    assert [(p.provider, p.reason, p.source) for p in response.providers] == [
        ("notion", "You mentioned Notion docs.", "conversation"),
        ("slack", service.INBOX_DETECTED_PROVIDER_REASON, "inbox"),
        ("github", service.INBOX_DETECTED_PROVIDER_REASON, "inbox"),
    ]


@pytest.mark.asyncio
async def test_run_provider_recommendations_persists_merged_inbox_tools(
    mocker: MockerFixture,
):
    mocker.patch.object(
        recommend,
        "generate_recommendations",
        AsyncMock(
            return_value=[
                recommend.RecommendedProvider(
                    provider="slack", reason="You mentioned Slack."
                )
            ]
        ),
    )
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(
            return_value=(
                SimpleNamespace(scanned_providers=["google"]),
                [_detected("slack"), _detected("github")],
            )
        ),
    )
    update_words = mocker.patch.object(service.db, "update_take_words", AsyncMock())

    await service._run_provider_recommendations(USER_ID, "rec-1", "We use Slack.")

    update_words.assert_awaited_once()
    call_args, call_kwargs = update_words.call_args
    assert call_args == (USER_ID, "rec-1", "We use Slack.")
    assert call_kwargs["recommendedProviders"].data == [
        {
            "provider": "slack",
            "reason": "You mentioned Slack.",
            "source": "conversation",
        },
        {
            "provider": "github",
            "reason": service.INBOX_DETECTED_PROVIDER_REASON,
            "source": "inbox",
        },
    ]


@pytest.mark.asyncio
async def test_get_detected_tools_view_excludes_scanned_mail_provider_and_maps_mcp(
    mocker: MockerFixture,
):
    mocker.patch.object(
        recommend, "known_providers", return_value={p: None for p in KNOWN}
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(
            return_value=(
                SimpleNamespace(scanned_providers=["google"]),
                [
                    _detected("google"),
                    _detected("github"),
                    DetectedTool(
                        slug="sentry",
                        display_name="Sentry",
                        category="dev",
                        confidence="high",
                        native_provider=None,
                        mcp_name="mcp_sentry",
                        sources=["google"],
                    ),
                ],
            )
        ),
    )

    view = await service.get_detected_tools_view(USER_ID)
    assert view.ready is True
    assert view.mail_provider == "google"
    assert [(t.slug, t.provider_id, t.is_mcp) for t in view.tools] == [
        ("github", "github", False),
        ("sentry", "mcp_sentry", True),
    ]


@pytest.mark.asyncio
async def test_a_dismissed_tool_is_dropped_from_the_saved_inbox_picks(
    mocker: MockerFixture,
):
    """Inbox picks saved with the take outlive a later dismissal, so the read
    filters them; a hosted-MCP pick is matched to the dismissed tool's slug."""
    stored = [
        {
            "provider": "mcp_sentry",
            "reason": service.INBOX_DETECTED_PROVIDER_REASON,
            "source": "inbox",
        },
        {
            "provider": "github",
            "reason": service.INBOX_DETECTED_PROVIDER_REASON,
            "source": "inbox",
        },
    ]
    mocker.patch.object(
        service.db,
        "get_dump",
        AsyncMock(return_value=_dump(recommendedProviders=stored)),
    )
    mocker.patch.object(
        service, "get_dismissed_tool_slugs", AsyncMock(return_value={"sentry"})
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(return_value=(SimpleNamespace(scanned_providers=["google"]), [])),
    )

    response = await service.get_recommended_providers(USER_ID)

    assert response.ready is True
    assert [(p.provider, p.source) for p in response.providers] == [("github", "inbox")]


@pytest.mark.asyncio
async def test_inbox_lookup_failure_never_breaks_recommended_providers(
    mocker: MockerFixture,
):
    stored = [{"provider": "slack", "reason": "You mentioned Slack."}]
    mocker.patch.object(
        service.db,
        "get_dump",
        AsyncMock(return_value=_dump(recommendedProviders=stored)),
    )
    mocker.patch.object(
        service,
        "get_detected_tools",
        AsyncMock(side_effect=RuntimeError("db down")),
    )

    response = await service.get_recommended_providers(USER_ID)

    assert response.ready is True
    assert [p.provider for p in response.providers] == ["slack"]
