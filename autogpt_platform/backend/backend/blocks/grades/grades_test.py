import runpy
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import ClientError
from pydantic import SecretStr, ValidationError

from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials, BlockEffect
from backend.sdk.registry import AutoRegistry
from backend.util.exceptions import BlockExecutionError, BlockInputError
from backend.util.request import Response

from . import businesses, replies, review_requests, reviews

KEY = "sample-grades-key"
CREDENTIALS = APIKeyCredentials(provider="grades", api_key=SecretStr(KEY))
META = {"id": CREDENTIALS.id, "provider": "grades", "type": "api_key"}
BIZ = "11111111-1111-4111-8111-111111111111"
REV = "22222222-2222-4222-8222-222222222222"
BASE = "https://app.grades.com/api/v1"


@pytest.fixture
def send(mocker):
    return mocker.patch("backend.util.request.Requests.request", new_callable=AsyncMock)


def reply(payload: object, status: int = 200, headers: dict | None = None):
    response = Mock(spec=Response, status=status, ok=200 <= status < 300)
    response.json.return_value = payload
    response.headers = headers or {}
    return response


async def execute(block, effect=BlockEffect.READ, credentials=CREDENTIALS, **inputs):
    assert block.effect == effect
    return {
        k: v
        async for k, v in block.execute(
            {"credentials": META, **inputs},
            execution_context=ExecutionContext(),
            credentials=credentials,
        )
    }


def sent(send) -> tuple[str, str, dict]:
    method, url = send.call_args.args
    return method, url, send.call_args.kwargs


def test_a_server_key_never_becomes_a_shared_credential(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("GRADES_API_KEY", "server-key-must-not-be-shared")
    monkeypatch.setattr(AutoRegistry, "_providers", {})
    monkeypatch.setattr(AutoRegistry, "_default_credentials", [])
    monkeypatch.setattr(AutoRegistry, "_api_key_mappings", {})

    runpy.run_path(str(Path(__file__).with_name("_api.py")))

    provider = AutoRegistry.get_provider("grades")
    assert provider is not None
    assert provider.supported_auth_types == {"api_key"}
    assert provider.default_credentials == []
    assert AutoRegistry.get_all_credentials() == []
    assert "grades" not in AutoRegistry._api_key_mappings


async def test_list_the_businesses_a_key_reaches(send):
    send.return_value = reply(
        {
            "data": [
                {
                    "uuid": BIZ,
                    "name": "Sample Dental",
                    "location_nickname": "Main Street",
                    "address": {"city": "Austin"},
                    "website": "https://example.com",
                }
            ]
        }
    )
    out = await execute(businesses.GradesListBusinessesBlock())
    method, url, kwargs = sent(send)
    assert (method, url) == ("GET", f"{BASE}/companies")
    assert kwargs["headers"]["Authorization"] == f"Bearer {KEY}"
    assert kwargs["allow_redirects"] is False
    assert out["count"] == 1
    business = out["business"]
    assert (business.id, business.name, business.city) == (
        BIZ,
        "Sample Dental",
        "Austin",
    )
    assert KEY not in str(out)


async def test_search_sends_only_the_filters_that_are_set_and_pages_on(send):
    review = {
        "uuid": REV,
        "source_name": "Google",
        "rating": 2,
        "author": "Sam",
        "text": "Long wait.",
        "external_url": "https://example.com/r/1",
        "needs_reply": True,
    }
    send.return_value = reply({"data": [review], "meta": {"next_cursor": "c2"}})
    block = reviews.GradesSearchReviewsBlock()
    out = await execute(
        block,
        business_id=BIZ,
        query=" wait ",
        needs_reply=True,
        max_rating=2,
        published_from="2026-12-01",
        limit=10,
    )
    method, url, kwargs = sent(send)
    assert (method, url) == ("GET", f"{BASE}/companies/{BIZ}/reviews")
    assert kwargs["params"] == {
        "limit": 10,
        "s": "wait",
        "needs_reply": "true",
        "max_rating": 2,
        "published_from": "2026-12-01",
    }
    assert out["review"].rating == 2
    assert out["review"].url == review["external_url"]
    assert out["next_cursor"] == "c2"

    send.return_value = reply({"data": [], "meta": {"next_cursor": None}})
    last = await execute(block, business_id=BIZ, cursor=out["next_cursor"])
    assert sent(send)[2]["params"] == {"limit": 25, "cursor": "c2"}
    assert last["count"] == 0
    assert "next_cursor" not in last


@pytest.mark.parametrize(
    "business_id", ["", "Sample Dental", BIZ + "/../admin", "11111111-1111"]
)
def test_only_a_business_id_reaches_the_url_path(business_id):
    with pytest.raises(ValidationError):
        reviews.GradesSearchReviewsBlock.Input(
            credentials=META, business_id=business_id
        )


@pytest.mark.parametrize(
    "invalid",
    [{"min_rating": 0}, {"max_rating": 6}, {"limit": 101}, {"query": "x" * 101}],
)
def test_invalid_filters_do_not_spend_a_request(invalid):
    with pytest.raises(ValidationError):
        reviews.GradesSearchReviewsBlock.Input.model_validate(
            {"credentials": META, "business_id": BIZ, **invalid}
        )


async def test_review_summary_for_a_period(send):
    send.return_value = reply(
        {
            "data": {
                "total": 4,
                "average_rating": 4.5,
                "unanswered": 1,
                "by_rating": {"5": 3, "4": 0, "3": 1, "2": 0, "1": 0, "unrated": 0},
                "by_platform": [
                    {"platform": "google", "name": "Google", "count": 4, "sources": []}
                ],
            }
        }
    )
    out = await execute(
        reviews.GradesReviewSummaryBlock(),
        business_id=BIZ,
        from_date="2026-11-01",
        to_date="2026-11-30",
    )
    _, url, kwargs = sent(send)
    assert url == f"{BASE}/companies/{BIZ}/stats/period"
    assert kwargs["params"] == {"from": "2026-11-01", "to": "2026-11-30"}
    assert (out["total"], out["average_rating"], out["unanswered"]) == (4, 4.5, 1)
    assert out["by_rating"]["5"] == 3
    assert out["by_platform"][0].count == 4


async def test_a_period_without_reviews_has_no_average(send):
    send.return_value = reply(
        {"data": {"total": 0, "average_rating": None, "unanswered": 0}}
    )
    out = await execute(
        reviews.GradesReviewSummaryBlock(),
        business_id=BIZ,
        from_date="2026-11-01",
        to_date="2026-11-30",
    )
    assert out["total"] == 0
    assert "average_rating" not in out


async def test_a_period_that_ends_before_it_starts_spends_no_request(send):
    with pytest.raises(BlockInputError, match="first day"):
        await execute(
            reviews.GradesReviewSummaryBlock(),
            business_id=BIZ,
            from_date="2026-12-02",
            to_date="2026-12-01",
        )
    send.assert_not_awaited()


async def test_draft_a_reply_without_posting_it(send):
    send.return_value = reply(
        {
            "data": {
                "draft": "Thanks, Sam.",
                "needs_review": True,
                "remaining_this_month": 7,
            }
        }
    )
    out = await execute(
        replies.GradesDraftReplyBlock(),
        effect=BlockEffect.EXTERNAL_JUDGED,
        business_id=BIZ,
        review_id=REV,
        instructions="  Mention the new hours. ",
    )
    method, url, kwargs = sent(send)
    assert (method, url) == (
        "POST",
        f"{BASE}/companies/{BIZ}/reviews/{REV}/reply-draft",
    )
    assert kwargs["json"] == {"instructions": "Mention the new hours."}
    assert out == {
        "draft": "Thanks, Sam.",
        "needs_review": True,
        "remaining_this_month": 7,
    }


async def test_a_draft_that_is_not_ready_is_an_error_not_an_empty_reply(send):
    send.return_value = reply(
        {"data": {"status": "pending", "retry_after_seconds": 5}}, status=202
    )
    with pytest.raises(BlockExecutionError, match="not ready"):
        await execute(
            replies.GradesDraftReplyBlock(),
            effect=BlockEffect.EXTERNAL_JUDGED,
            business_id=BIZ,
            review_id=REV,
        )


async def test_send_a_review_request_by_email_only(send):
    send.return_value = reply(
        {
            "data": {"id": "rr_9", "status": "pending", "held_message": None},
            "meta": {"existing": False, "held": None},
        },
        status=201,
    )
    out = await execute(
        review_requests.GradesSendReviewRequestBlock(),
        effect=BlockEffect.EXTERNAL,
        business_id=BIZ,
        email="sam@example.com",
        name="Sam",
        external_ref="job-42",
        delay_minutes=60,
    )
    method, url, kwargs = sent(send)
    assert (method, url) == ("POST", f"{BASE}/companies/{BIZ}/review-requests")
    assert kwargs["json"] == {
        "contact": {"email": "sam@example.com", "name": "Sam"},
        "channels": ["email"],
        "external_ref": "job-42",
        "delay_minutes": 60,
    }
    assert out == {"request_id": "rr_9", "status": "pending", "existing": False}


async def test_a_reference_already_sent_is_reported_and_a_hold_explained(send):
    send.return_value = reply(
        {
            "data": {"id": "rr_1", "status": "pending"},
            "meta": {"existing": True, "held": {"message": "Sending is paused."}},
        }
    )
    out = await execute(
        review_requests.GradesSendReviewRequestBlock(),
        effect=BlockEffect.EXTERNAL,
        business_id=BIZ,
        email="sam@example.com",
        external_ref="job-42",
    )
    assert out["existing"] is True
    assert out["note"] == "Sending is paused."


@pytest.mark.parametrize("email", ["", "sam", "sam@example", "a b@example.com"])
def test_a_request_needs_an_email_address(email):
    with pytest.raises(ValidationError):
        review_requests.GradesSendReviewRequestBlock.Input(
            credentials=META, business_id=BIZ, email=email
        )


@pytest.mark.parametrize(
    "status, payload, message",
    [
        (200, ["not", "an", "object"], "unreadable"),
        (302, {}, "HTTP 302"),
        (401, {"detail": KEY}, "rejected the API key"),
        (403, {"detail": "This plan has no API access."}, "no API access"),
        (422, {"title": "The contact is opted out."}, "opted out"),
        (422, {"detail": f"Bad key {KEY}"}, r"Bad key \[hidden\]"),
        (400, {"title": "x" * 290 + KEY}, "HTTP 400"),
        (429, {}, "Try again in 30 seconds"),
        (503, {"detail": KEY}, "HTTP 503"),
    ],
)
async def test_an_error_answer_is_short_and_never_shows_the_key(
    send, status, payload, message
):
    send.return_value = reply(payload, status, headers={"Retry-After": "30"})
    with pytest.raises(BlockExecutionError, match=message) as caught:
        await execute(businesses.GradesListBusinessesBlock())
    assert KEY not in str(caught.value)
    assert send.await_count == 1


async def test_a_throttled_review_request_is_sent_once_and_never_retried(mocker):
    raw = mocker.patch(
        "backend.util.request.Requests._request",
        new_callable=AsyncMock,
        return_value=reply({}, 429),
    )
    wait = mocker.patch("backend.util.request.sleep", new_callable=AsyncMock)
    with pytest.raises(BlockExecutionError, match="too many requests"):
        await execute(
            review_requests.GradesSendReviewRequestBlock(),
            effect=BlockEffect.EXTERNAL,
            business_id=BIZ,
            email="sam@example.com",
        )
    assert raw.await_count == 1
    wait.assert_not_awaited()


async def test_a_network_failure_is_reported_plainly(send):
    send.side_effect = ClientError(f"connection reset {KEY}")
    with pytest.raises(
        BlockExecutionError, match="Could not reach Grades.com"
    ) as caught:
        await execute(businesses.GradesListBusinessesBlock())
    assert KEY not in str(caught.value)


async def test_a_broken_connection_on_a_send_reports_an_unknown_outcome(send):
    send.side_effect = ClientError("connection reset")
    with pytest.raises(BlockExecutionError, match="not known whether") as caught:
        await execute(
            review_requests.GradesSendReviewRequestBlock(),
            effect=BlockEffect.EXTERNAL,
            business_id=BIZ,
            email="sam@example.com",
            external_ref="job-42",
        )
    assert "Try again later" not in str(caught.value)
    assert send.await_count == 1


async def test_a_credential_for_another_service_is_refused_before_sending(send):
    other = APIKeyCredentials(provider="sam_gov", api_key=SecretStr(KEY))
    with pytest.raises(ValueError, match="Grades.com connection"):
        await businesses.GradesListBusinessesBlock.request(other, "GET", "/companies")
    send.assert_not_awaited()
