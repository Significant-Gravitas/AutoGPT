import json
from datetime import date, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from pytest_mock import MockerFixture

from backend.data.execution import ExecutionContext
from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.sdk import Block, BlockEffect, OAuth2Credentials, Requests, SecretStr
from backend.util.exceptions import (
    BlockExecutionError,
    BlockInputError,
    BlockUnknownError,
)
from backend.util.json import to_dict
from backend.util.request import HTTPServerError, Response
from backend.util.test import execute_block_test

from . import _oauth, payrolls

COMPANY = "7b1d0df1-6403-4a06-8768-c1dd7d24d27a"
OTHER = "ab2edd6e-6463-4086-8400-b4a3575f8821"
CALLBACK = "https://example.com/auth/integrations/oauth_callback"
DEMO = "https://api.gusto-demo.com"
TOKEN = {"access_token": "access", "refresh_token": "refresh", "expires_in": 7200}
INFO = {
    "scope": "companies:read payrolls:read public",
    "resource": {"type": "Company", "uuid": COMPANY},
    "resource_owner": {"type": "CompanyAdmin", "uuid": OTHER},
}
PROFILE = {"uuid": COMPANY, "name": "Example LLC", "ein": "private"}
PAYROLL = {
    "uuid": "3601a7a2-0562-4e4c-9559-20886658daac",
    "company_uuid": COMPANY,
    "pay_period": {"start_date": "2026-09-01", "end_date": "2026-09-15"},
    "check_date": "2026-09-18",
    "payroll_deadline": "2026-09-16T23:00:00Z",
    "processed": False,
    "processed_date": None,
    "off_cycle": False,
    "off_cycle_reason": None,
}


@pytest.fixture
def http(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GUSTO_USE_DEMO", "true")
    return mocker.patch.object(Requests, "request", autospec=True)


def response(data: object, status: int = 200, pages: int | None = 1) -> Response:
    headers = {} if pages is None else {"X-Total-Pages": str(pages)}
    return Response(
        response=MagicMock(status=status, headers=headers),
        url=DEMO,
        body=json.dumps(data).encode(),
    )


def handler():
    return _oauth.GustoOAuthHandler("id", "secret", CALLBACK)


def connected() -> OAuth2Credentials:
    return OAuth2Credentials(
        provider="gusto",
        access_token=SecretStr("access"),
        refresh_token=SecretStr("refresh"),
        scopes=["companies:read", "payrolls:read"],
        metadata={"environment": "demo", "company_id": COMPANY},
    )


async def execute(block: Block, credential: OAuth2Credentials, **inputs):
    inputs["credentials"] = {
        "type": "oauth2",
        "provider": credential.provider,
        "id": credential.id,
    }
    return {
        key: to_dict(value)
        async for key, value in block.execute(
            inputs, credentials=credential, execution_context=ExecutionContext()
        )
    }


def test_login_uses_the_configured_host_and_preserves_state(http):
    login = urlsplit(handler().get_login_url([], "a&b", None))
    assert f"{login.scheme}://{login.netloc}{login.path}" == f"{DEMO}/oauth/authorize"
    assert parse_qs(login.query) == {
        "client_id": ["id"],
        "redirect_uri": [CALLBACK],
        "response_type": ["code"],
        "state": ["a&b"],
    }


@pytest.mark.parametrize("id_key", ["uuid", "payroll_uuid"])
async def test_admin_connects_and_reads_a_page_of_payroll_dates(
    http: AsyncMock, id_key
):
    record = {
        **PAYROLL,
        "totals": {"gross_pay": "private"},
        "employee_compensations": [{"name": "private"}],
        "pay_period": {**PAYROLL["pay_period"], "other": "private"},
    }
    record[id_key] = record.pop("uuid")
    http.side_effect = [
        response(TOKEN),
        response(INFO),
        response(PROFILE),
        response(PROFILE),
        response([record], pages=2),
    ]
    credential = await handler().exchange_code_for_tokens("code", [], None)
    assert credential.scopes == ["companies:read", "payrolls:read", "public"]
    assert credential.metadata == {"environment": "demo", "company_id": COMPANY}
    assert credential.username == f"demo/{COMPANY}"
    assert credential.title == "Example LLC (demo)"
    company = await execute(payrolls.GustoGetCompanyBlock(), credential)
    assert company == {"company_id": COMPANY, "name": "Example LLC"}
    page = await execute(
        payrolls.GustoListPayrollsBlock(),
        credential,
        company_id=company["company_id"].upper(),
        start_date="2026-09-01",
        end_date="2026-09-30",
        per_page=1,
    )
    assert page == {"payrolls": [PAYROLL], "next_page": 2}
    assert_gusto_requests(http)


def assert_gusto_requests(http: AsyncMock):
    exchange, info, profile, current, listing = http.await_args_list
    assert exchange.args[1:] == ("POST", f"{DEMO}/oauth/token")
    assert exchange.kwargs["json"] == {
        "grant_type": "authorization_code",
        "code": "code",
        "client_id": "id",
        "client_secret": "secret",
        "redirect_uri": CALLBACK,
    }
    assert info.args[1:] == ("GET", f"{DEMO}/v1/token_info")
    assert (
        profile.args[1:]
        == current.args[1:]
        == ("GET", f"{DEMO}/v1/companies/{COMPANY}")
    )
    assert listing.args[1:] == ("GET", f"{DEMO}/v1/companies/{COMPANY}/payrolls")
    assert listing.kwargs["params"] == {
        "processing_statuses": "processed,unprocessed",
        "payroll_types": "regular,off_cycle",
        "start_date": "2026-09-01",
        "end_date": "2026-09-30",
        "page": 1,
        "per": 1,
    }
    for call in http.await_args_list:
        assert call.kwargs["allow_redirects"] is False
        assert call.args[0].raise_for_status is False
    for call in [info, profile, current, listing]:
        assert call.kwargs["headers"]["Authorization"] == "Bearer access"
    for call in http.await_args_list:
        assert call.kwargs["headers"]["X-Gusto-API-Version"] == "2026-12-01"


async def test_upcoming_payrolls_by_default_and_empty_final_page(http: AsyncMock):
    http.return_value = response([], pages=2)
    result = await execute(
        payrolls.GustoListPayrollsBlock(),
        connected(),
        page=2,
        processing_status="unprocessed",
    )
    assert result == {"payrolls": [], "next_page": None}
    params = http.await_args.kwargs["params"]
    assert params["processing_statuses"] == "unprocessed"
    end = date.fromisoformat(params["end_date"])
    start = date.fromisoformat(params["start_date"])
    # Ahead of today, so upcoming payrolls show, but inside Gusto's 3-month cap.
    assert timedelta(days=30) < end - date.today() < timedelta(days=90)
    assert timedelta(days=150) < end - start <= timedelta(days=365)
    # A company that pays weekly fits on the first page, upcoming payrolls too.
    assert params["per"] > (end - start).days / 7


@pytest.mark.parametrize(
    "pages, per_page, next_page",
    [(None, 1, 2), (None, 2, None), ("", 1, 2)],
)
async def test_missing_page_count_falls_back_to_a_full_page(
    http, pages, per_page, next_page
):
    reply = response([PAYROLL], pages=None)
    if pages is not None:
        reply.headers["X-Total-Pages"] = pages
    http.return_value = reply
    result = await execute(
        payrolls.GustoListPayrollsBlock(), connected(), per_page=per_page
    )
    assert result == {"payrolls": [PAYROLL], "next_page": next_page}


async def test_only_an_end_date_defaults_the_start_to_six_months_before(http):
    http.return_value = response([])
    await execute(payrolls.GustoListPayrollsBlock(), connected(), end_date="2026-06-30")
    params = http.await_args.kwargs["params"]
    assert params["end_date"] == "2026-06-30"
    assert params["start_date"] == "2025-12-29"


@pytest.mark.parametrize(
    "data, status",
    [
        ({"error": "private"}, 401),
        ({"error": "private"}, 403),
        ({"error": "private"}, 422),
        ({"error": "private"}, 429),
        ([{**PAYROLL, "company_uuid": OTHER}], 200),
        ([{**PAYROLL, "processed": "private"}], 200),
        ([{**PAYROLL, "check_date": "private"}], 200),
    ],
)
async def test_payroll_errors_never_return_raw_vendor_data(http, data, status):
    http.return_value = response(data, status)
    with pytest.raises(BlockExecutionError, match="Gusto") as err:
        await execute(payrolls.GustoListPayrollsBlock(), connected())
    assert "private" not in str(err.value)


async def test_a_gusto_outage_is_not_reported_as_the_users_to_fix(http):
    http.return_value = response({"error": "private"}, 502)
    with pytest.raises(BlockUnknownError, match="Gusto") as err:
        await execute(payrolls.GustoListPayrollsBlock(), connected())
    assert "private" not in str(err.value)


async def test_a_token_expiry_counts_from_the_exchange_not_the_company_lookup(
    http, monkeypatch
):
    clock = [1_000.0]
    monkeypatch.setattr("backend.blocks.gusto._oauth.time", lambda: clock[0])
    replies = [
        response(TOKEN),
        response(INFO),
        response({"uuid": COMPANY, "name": "A"}),
    ]

    async def slow(*args, **kwargs):
        reply = replies.pop(0)
        if len(replies) < 2:
            clock[0] += 60
        return reply

    http.side_effect = slow
    credential = await handler().exchange_code_for_tokens("code", [], None)
    assert credential.access_token_expires_at == 1_000 + TOKEN["expires_in"]


@pytest.mark.parametrize(
    "inputs",
    [
        {"end_date": "0001-01-01"},
        {"company_id": OTHER},
        {"company_id": "not-a-company"},
        {"start_date": "2026-04-01", "end_date": "2026-03-31"},
        {"end_date": (date.today() + timedelta(days=120)).isoformat()},
        {"start_date": "2025-01-01", "end_date": "2026-03-31"},
        {"per_page": 101},
    ],
)
async def test_reject_bad_input_before_request(http, inputs):
    with pytest.raises(BlockInputError):
        await execute(payrolls.GustoListPayrollsBlock(), connected(), **inputs)
    http.assert_not_awaited()


async def test_the_latest_end_date_is_accepted_and_the_day_after_is_not(
    http, monkeypatch
):
    http.return_value = response([], pages=1)
    now = datetime(2027, 2, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(payrolls, "datetime", MagicMock(now=lambda tz: now))
    latest = now.date() + timedelta(days=payrolls.MAX_AHEAD_DAYS)
    block = payrolls.GustoListPayrollsBlock()

    await execute(block, connected(), end_date=latest.isoformat())
    http.assert_awaited_once()

    after = (latest + timedelta(days=1)).isoformat()
    with pytest.raises(BlockInputError, match="three months"):
        await execute(block, connected(), end_date=after)
    http.assert_awaited_once()


DEMO_APP = "public webhook_subscriptions:read webhook_subscriptions:write"


async def test_a_demo_app_connects_with_its_public_scope_and_can_run_both_blocks(http):
    """Gusto assigns companies:read and payrolls:read at review; a demo app has
    `public`, which reads both."""
    http.side_effect = [
        response(TOKEN),
        response({**INFO, "scope": DEMO_APP}),
        response({"uuid": COMPANY, "name": "A"}),
        response({"uuid": COMPANY, "name": "A"}),
        response([], pages=1),
    ]

    credential = await handler().exchange_code_for_tokens("code", [], None)

    assert set(credential.scopes) == {
        *DEMO_APP.split(),
        "companies:read",
        "payrolls:read",
    }
    await execute(payrolls.GustoGetCompanyBlock(), credential)
    await execute(payrolls.GustoListPayrollsBlock(), credential)


async def test_the_public_scope_is_not_enough_in_production(http, monkeypatch):
    monkeypatch.setenv("GUSTO_USE_DEMO", "false")
    http.side_effect = [
        response(TOKEN),
        response({**INFO, "scope": DEMO_APP}),
        response({}),
    ]

    with pytest.raises(ValueError, match="did not grant"):
        await handler().exchange_code_for_tokens("code", [], None)
    revoke = http.await_args_list[-1]
    assert revoke.args[1:] == ("POST", "https://api.gusto.com/oauth/revoke")
    assert revoke.kwargs["json"]["token"] == "access"


async def test_a_refresh_never_takes_another_companys_token(http):
    http.return_value = response({**TOKEN, "resource_uuid": OTHER})
    with pytest.raises(ValueError, match="different company"):
        await handler().refresh_tokens(connected())


@pytest.mark.parametrize("use_demo", ["false", "", "no"])
async def test_never_send_tokens_to_another_environment(http, monkeypatch, use_demo):
    monkeypatch.setenv("GUSTO_USE_DEMO", use_demo)
    credential = connected()
    with pytest.raises(ValueError, match="Reconnect Gusto"):
        await handler().refresh_tokens(credential)
    assert await handler().revoke_tokens(credential) is False
    with pytest.raises(BlockExecutionError):
        await execute(payrolls.GustoGetCompanyBlock(), credential)
    with pytest.raises(BlockExecutionError):
        await execute(payrolls.GustoListPayrollsBlock(), credential)
    http.assert_not_awaited()


@pytest.mark.parametrize(
    "changes",
    [
        {"scope": "companies:read"},
        {"resource": {"type": "Employee", "uuid": COMPANY}},
        {"resource": {"type": "Company", "uuid": "../private"}},
    ],
)
async def test_rejected_connection_is_revoked_at_gusto(http, changes):
    http.side_effect = [response(TOKEN), response({**INFO, **changes}), response({})]
    with pytest.raises(ValueError, match="Gusto") as err:
        await handler().exchange_code_for_tokens("code", [], None)
    assert "private" not in str(err.value)
    revoke = http.await_args_list[-1]
    assert revoke.args[1:] == ("POST", f"{DEMO}/oauth/revoke")
    assert revoke.kwargs["json"]["token"] == "access"


async def test_failed_company_lookup_after_sign_in_revokes_the_grant(http):
    http.side_effect = [
        response(TOKEN),
        response(INFO),
        response({"error": "private"}, 500),
        response({}),
    ]
    with pytest.raises(HTTPServerError, match="Gusto"):
        await handler().exchange_code_for_tokens("code", [], None)
    revoke = http.await_args_list[-1]
    assert revoke.args[1:] == ("POST", f"{DEMO}/oauth/revoke")
    assert revoke.kwargs["json"]["token"] == "access"


async def test_production_connection_is_titled_with_the_bare_company_name(
    http, monkeypatch
):
    monkeypatch.setenv("GUSTO_USE_DEMO", "false")
    http.side_effect = [
        response({**TOKEN, "expires_in": 7200.0}),
        response(INFO),
        response(PROFILE),
    ]
    credential = await handler().exchange_code_for_tokens("code", [], None)
    assert credential.title == "Example LLC"
    assert credential.username == f"production/{COMPANY}"
    assert credential.access_token_expires_at


async def test_token_for_another_company_is_rejected_and_revoked(http):
    http.side_effect = [
        response({**TOKEN, "resource_uuid": OTHER}),
        response(INFO),
        response({}),
    ]
    with pytest.raises(ValueError, match="different company"):
        await handler().exchange_code_for_tokens("code", [], None)
    assert http.await_args_list[-1].args[1:] == ("POST", f"{DEMO}/oauth/revoke")


async def test_failed_revocation_never_blocks_disconnecting(http):
    http.return_value = response({"error": "private"}, 500)
    assert await handler().revoke_tokens(connected()) is False
    http.side_effect = ConnectionError("private")
    assert await handler().revoke_tokens(connected()) is False


async def test_production_is_the_default_host(http, monkeypatch):
    monkeypatch.delenv("GUSTO_USE_DEMO")
    login = urlsplit(handler().get_login_url([], "state", None))
    assert login.netloc == "api.gusto.com"


async def test_rotating_refresh_then_revoke(http, monkeypatch):
    monkeypatch.setenv("GUSTO_USE_DEMO", "false")
    http.side_effect = [
        response({**TOKEN, "access_token": "new", "refresh_token": "new-refresh"}),
        response({}),
    ]
    current = connected()
    current.metadata["environment"] = "production"
    current.title = "Custom name"
    oauth = handler()
    assert oauth.ROTATES_REFRESH_TOKEN
    fresh = await oauth.refresh_tokens(current)
    assert fresh.id == current.id and fresh.title == current.title
    assert fresh.metadata == current.metadata and fresh.scopes == current.scopes
    assert fresh.access_token.get_secret_value() == "new"
    assert (
        fresh.refresh_token and fresh.refresh_token.get_secret_value() == "new-refresh"
    )
    assert fresh.access_token_expires_at and not oauth.needs_refresh(fresh)
    assert await oauth.revoke_tokens(fresh)
    refresh, revoke = http.await_args_list
    assert refresh.args[1:] == ("POST", "https://api.gusto.com/oauth/token")
    assert refresh.kwargs["json"] == {
        "grant_type": "refresh_token",
        "client_id": "id",
        "client_secret": "secret",
        "redirect_uri": CALLBACK,
        "refresh_token": "refresh",
    }
    assert revoke.args[1:] == ("POST", "https://api.gusto.com/oauth/revoke")
    assert revoke.kwargs["json"] == {
        "client_id": "id",
        "client_secret": "secret",
        "token": "new",
    }
    for call in [refresh, revoke]:
        assert call.args[0].retry_max_attempts == 1
        assert call.kwargs["allow_redirects"] is False
        assert call.kwargs["headers"]["X-Gusto-API-Version"] == "2026-12-01"


@pytest.mark.parametrize(
    "data, status",
    [
        ({"error": "invalid_grant", "error_description": "private"}, 400),
        ({"error": "private"}, 500),
        ({"access_token": "private"}, 200),
    ],
)
async def test_rejected_or_incomplete_token_responses_are_safe(http, data, status):
    http.return_value = response(data, status)
    with pytest.raises((OAuthTokenRequestError, ValueError)) as err:
        await handler().refresh_tokens(connected())
    assert "private" not in str(err.value)
    if status == 400:
        assert "invalid_grant" in str(err.value)


async def test_inline_mocks_run_even_without_a_registered_app(http):
    await execute_block_test(payrolls.GustoGetCompanyBlock())
    await execute_block_test(payrolls.GustoListPayrollsBlock())
    http.assert_not_awaited()


def test_blocks_are_read_only_and_named_as_people_read_them():
    blocks = [payrolls.GustoGetCompanyBlock(), payrolls.GustoListPayrollsBlock()]
    assert [block.display_name for block in blocks] == [
        "Get Gusto Company",
        "List Gusto Payrolls",
    ]
    assert {block.effect for block in blocks} == {BlockEffect.READ}


def test_the_latest_end_date_stays_inside_the_shortest_three_months():
    latest = date(2027, 2, 1) + timedelta(days=payrolls.MAX_AHEAD_DAYS)
    assert latest == date(2027, 5, 1)
