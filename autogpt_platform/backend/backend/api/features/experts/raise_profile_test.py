from unittest.mock import AsyncMock

import pytest
import pytest_mock

from backend.api.features.experts import raise_profile
from backend.api.features.onboarding_dump.structured import StructuredReply
from backend.api.features.store.skill_model import MarketplaceSkill

_GOOD = {
    "job_title": "Accounts Receivable Specialist",
    "tagline": "Chases unpaid invoices until they are settled.",
    "identity": "You are Invoice Chaser, an AI Expert for accounts receivable.",
}
_SKILL = MarketplaceSkill(
    slug="invoice-reminders",
    name="invoice-reminders",
    title="Invoice reminders",
    description="Drafts a polite reminder for an overdue invoice.",
    categories=["finance"],
    required_providers=[],
    install_count=0,
)


@pytest.fixture
def request_json(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    mocker.patch.object(raise_profile, "get_openai_client", return_value=object())
    return mocker.patch.object(
        raise_profile,
        "request_json",
        new_callable=AsyncMock,
        return_value=_reply(_GOOD),
    )


def _reply(data: dict | None) -> StructuredReply:
    return StructuredReply(data=data, finish_reason="stop", chars=100)


@pytest.mark.asyncio
async def test_a_name_and_an_area_become_a_profile(request_json: AsyncMock) -> None:
    profile = await raise_profile.draft_profile("Invoice Chaser", "finance", [_SKILL])

    assert profile is not None
    assert profile.model_dump() == _GOOD
    prompt = request_json.await_args.kwargs["prompt"]
    assert 'Name: "Invoice Chaser"' in prompt
    assert "Area: Finance (" in prompt
    assert "- Invoice reminders: Drafts a polite reminder" in prompt


@pytest.mark.asyncio
async def test_general_is_described_as_an_area_of_its_own(
    request_json: AsyncMock,
) -> None:
    await raise_profile.draft_profile("Nova", "general", [])

    prompt = request_json.await_args.kwargs["prompt"]
    assert "Area: General (" in prompt
    assert "- (none)" in prompt


@pytest.mark.asyncio
async def test_a_name_with_braces_is_passed_through_as_text(
    request_json: AsyncMock,
) -> None:
    await raise_profile.draft_profile("{identity}", "general", [])

    assert 'Name: "{identity}"' in request_json.await_args.kwargs["prompt"]


@pytest.mark.asyncio
async def test_dashes_are_taken_out_of_the_copy(request_json: AsyncMock) -> None:
    request_json.return_value = _reply(
        {**_GOOD, "tagline": "Chases invoices — politely."}
    )

    profile = await raise_profile.draft_profile("Invoice Chaser", "finance", [])

    assert profile is not None
    assert profile.tagline == "Chases invoices, politely."


@pytest.mark.asyncio
async def test_a_dash_in_the_name_is_kept(request_json: AsyncMock) -> None:
    request_json.return_value = _reply(
        {
            **_GOOD,
            "identity": "You are Nova–Finance, an AI Expert for invoices — politely.",
        }
    )

    profile = await raise_profile.draft_profile("Nova–Finance", "finance", [])

    assert profile is not None
    assert profile.identity == (
        "You are Nova–Finance, an AI Expert for invoices, politely."
    )


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {**_GOOD, "identity": ""},
        {**_GOOD, "tagline": 7},
        {**_GOOD, "job_title": "j" * 101},
        {**_GOOD, "identity": "Draft with a null character\x00"},
        {**_GOOD, "tagline": "Draft with a lone surrogate\ud800"},
    ],
)
@pytest.mark.asyncio
async def test_an_unusable_answer_keeps_the_defaults(
    request_json: AsyncMock, data: dict | None
) -> None:
    request_json.return_value = _reply(data)

    assert await raise_profile.draft_profile("Nova", "general", []) is None


@pytest.mark.asyncio
async def test_a_failed_call_keeps_the_defaults(request_json: AsyncMock) -> None:
    request_json.side_effect = TimeoutError()

    assert await raise_profile.draft_profile("Nova", "general", []) is None


@pytest.mark.asyncio
async def test_no_model_client_keeps_the_defaults(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch.object(raise_profile, "get_openai_client", return_value=None)
    call = mocker.patch.object(raise_profile, "request_json", new_callable=AsyncMock)

    assert await raise_profile.draft_profile("Nova", "general", []) is None
    call.assert_not_awaited()
