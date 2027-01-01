"""How the client signs requests, retries, words refusals and finds the account."""

import pytest
from aiohttp import ClientConnectionError

from backend.blocks.callrail._api import CallRailAPI, CallRailError
from backend.blocks.callrail._fake_callrail_test import (
    ACCOUNT,
    ACCOUNT_ID,
    CALL,
    CALL_ID,
    OTHER_ACCOUNT_ID,
    accounts,
    fake_callrail,
    reply,
    run,
)
from backend.blocks.callrail.call_updates import CallRailUpdateCallBlock
from backend.blocks.callrail.calls import CallRailGetCallBlock
from backend.blocks.callrail.companies import CallRailFindCompaniesBlock
from backend.sdk import APIKeyCredentials, SecretStr
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

COMPANIES = f"GET {ACCOUNT}/companies.json"
NO_COMPANIES = {"page": 1, "total_pages": 1, "total_records": 0, "companies": []}


def credentials(key: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="callrail", api_key=SecretStr(key), title="Key", expires_at=None
    )


async def test_a_request_carries_the_key_and_says_who_is_asking():
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, NO_COMPANIES)
        await run(CallRailFindCompaniesBlock())
    [sent] = callrail.sent(COMPANIES)
    assert sent["headers"]["Authorization"] == 'Token token="mock-callrail-api-key"'
    assert sent["headers"]["Request-From"] == "autogpt"
    assert sent["allow_redirects"] is False
    assert sent["timeout"].total


@pytest.mark.parametrize("key", ["", "two words", 'quote"d', "line\nbreak"])
def test_a_key_that_would_break_the_header_is_refused(key: str):
    with pytest.raises(CallRailError) as refused:
        CallRailAPI(credentials(key))
    assert refused.value.status_code == 401


def test_a_pasted_key_loses_the_spaces_around_it():
    CallRailAPI(credentials("  abc123\n"))


@pytest.mark.parametrize("failure", [reply({}, 503), ClientConnectionError("x")])
async def test_a_read_is_tried_again_after_an_outage(failure):
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, failure, NO_COMPANIES)
        assert (await run(CallRailFindCompaniesBlock()))["companies"] == []
        assert callrail.sleep.await_count == 1


async def test_a_long_outage_is_a_platform_error_without_the_reply():
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, reply(b"<html>secret</html>", 500))
        with pytest.raises(BlockUnknownError) as failed:
            await run(CallRailFindCompaniesBlock())
        assert len(callrail.sent(COMPANIES)) == 3
    assert "HTTP 500" in str(failed.value) and "secret" not in str(failed.value)


async def test_a_used_up_allowance_is_not_spent_further():
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, reply({}, 429))
        with pytest.raises(BlockExecutionError, match="1,000 an hour"):
            await run(CallRailFindCompaniesBlock())
        assert len(callrail.sent(COMPANIES)) == 1


async def test_a_dead_key_asks_for_a_new_connection():
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", reply({}, 401))
        with pytest.raises(BlockExecutionError, match="does not accept this") as error:
            await run(CallRailFindCompaniesBlock())
    assert isinstance(error.value.__cause__, CallRailError)
    assert error.value.__cause__.status_code == 401


@pytest.mark.parametrize("probe", [accounts(("North", ACCOUNT_ID)), reply({}, 403)])
async def test_a_401_with_a_working_key_does_not_ask_for_a_new_connection(probe):
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", probe)
        callrail.on(COMPANIES, reply({}, 401))
        with pytest.raises(BlockExecutionError, match="does not let this") as error:
            await run(CallRailFindCompaniesBlock(), account=ACCOUNT_ID)
    assert isinstance(error.value.__cause__, CallRailError)
    assert error.value.__cause__.status_code == 403


@pytest.mark.parametrize("probe", [TimeoutError(), reply({}, 503), reply({}, 429)])
async def test_a_key_is_not_called_dead_when_callrail_cannot_say(probe):
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, reply({}, 401))
        callrail.on("GET /a.json", probe)
        with pytest.raises(BlockUnknownError, match="Nothing was changed"):
            await run(CallRailFindCompaniesBlock(), account=ACCOUNT_ID)


async def test_a_read_only_key_is_told_about_allow_writes():
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", reply({"error": "No permission"}, 403))
        with pytest.raises(BlockExecutionError, match="Allow Writes"):
            await run(CallRailUpdateCallBlock(), call_id=CALL_ID, tags=["Quote"])


async def test_a_change_refused_with_a_401_by_a_working_key_is_about_allow_writes():
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", reply({}, 401))
        with pytest.raises(BlockExecutionError, match="Allow Writes") as refused:
            await run(
                CallRailUpdateCallBlock(),
                account=ACCOUNT_ID,
                call_id=CALL_ID,
                tags=["Quote"],
            )
        assert len(callrail.sent(f"PUT {CALL}")) == 1
        assert callrail.params("GET /a.json") == {"per_page": "1"}
    assert isinstance(refused.value.__cause__, CallRailError)
    assert refused.value.__cause__.status_code == 403


async def test_a_change_refused_with_a_401_by_a_dead_key_asks_for_a_new_one():
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", reply({}, 401))
        callrail.on("GET /a.json", reply({}, 401))
        with pytest.raises(BlockExecutionError, match="does not accept this") as error:
            await run(
                CallRailUpdateCallBlock(),
                account=ACCOUNT_ID,
                call_id=CALL_ID,
                tags=["Quote"],
            )
    assert isinstance(error.value.__cause__, CallRailError)
    assert error.value.__cause__.status_code == 401


async def test_a_refusal_shows_callrails_reason_on_one_line():
    body = {"error": "Dates must be within\n25 months." + "x" * 500}
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, reply(body, 400))
        with pytest.raises(BlockExecutionError) as refused:
            await run(CallRailFindCompaniesBlock())
    assert "Dates must be within 25 months." in str(refused.value)
    assert len(str(refused.value)) < 400


@pytest.mark.parametrize("body", [b"<p>token 123</p>", b'{"errors": ["token 123"]}'])
async def test_a_refusal_in_another_shape_is_not_quoted(body: bytes):
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, reply(body, 422))
        with pytest.raises(BlockExecutionError, match="HTTP 422") as refused:
            await run(CallRailFindCompaniesBlock())
    assert "123" not in str(refused.value)


@pytest.mark.parametrize("status", [302, 200])
async def test_a_page_that_is_not_the_api_is_not_taken_for_an_answer(status: int):
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, reply(b"<html>Sam Patel</html>", status))
        with pytest.raises(BlockUnknownError) as failed:
            await run(CallRailFindCompaniesBlock())
    assert "Sam" not in str(failed.value)


async def test_a_redirected_write_is_not_reported_as_done():
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", reply(b"", 302))
        with pytest.raises(BlockUnknownError, match="Check the call in CallRail"):
            await run(CallRailUpdateCallBlock(), call_id=CALL_ID, tags=["Quote"])


@pytest.mark.parametrize("call_id", ["../users", "COM123", "CAL1/recording", ""])
async def test_an_id_that_is_not_a_calls_is_refused_before_asking(call_id: str):
    with fake_callrail() as callrail:
        with pytest.raises(BlockExecutionError, match="is not a CallRail call ID"):
            await run(CallRailGetCallBlock(), call_id=call_id)
        assert callrail.calls == []


@pytest.mark.parametrize("account", [ACCOUNT_ID, "227799611"])
async def test_an_account_id_is_used_without_looking_it_up(account: str):
    route = f"GET /a/{account}/companies.json"
    with fake_callrail() as callrail:
        callrail.on(route, NO_COMPANIES)
        await run(CallRailFindCompaniesBlock(), account=account)
        assert [name for name, _ in callrail.calls] == [route]


async def test_an_account_is_found_by_name():
    with fake_callrail() as callrail:
        callrail.on(
            "GET /a.json", accounts(("North", OTHER_ACCOUNT_ID), ("South", ACCOUNT_ID))
        )
        callrail.on(COMPANIES, NO_COMPANIES)
        await run(CallRailFindCompaniesBlock(), account=" south ")
        assert len(callrail.sent(COMPANIES)) == 1
        assert callrail.params("GET /a.json") == {"per_page": "250"}


@pytest.mark.parametrize("listed", ["", "../users", "ACC1/calls", "ACC1\n"])
async def test_a_listed_account_that_would_change_the_path_is_not_used(listed: str):
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts(("North", listed)))
        with pytest.raises(BlockUnknownError, match="could not be read"):
            await run(CallRailFindCompaniesBlock())
        assert [name for name, _ in callrail.calls] == ["GET /a.json"]


@pytest.mark.parametrize(
    ("account", "names", "problem"),
    [
        ("", ("North", "South"), "reaches several CallRail accounts"),
        ("West", ("North", "South"), "no CallRail account named 'West'"),
        ("North", ("North", "North"), "Several CallRail accounts are named 'North'"),
    ],
)
async def test_an_unclear_account_is_never_guessed(account, names, problem):
    listed = zip(names, (ACCOUNT_ID, OTHER_ACCOUNT_ID))
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts(*listed))
        with pytest.raises(BlockExecutionError, match=problem) as refused:
            await run(CallRailFindCompaniesBlock(), account=account)
    assert ACCOUNT_ID in str(refused.value) and OTHER_ACCOUNT_ID in str(refused.value)


@pytest.mark.parametrize(
    "account, names, total, ending",
    [
        ("Acme", ["Acme", "Acme", *["Other"] * 28], None, f"({ACCOUNT_ID})."),
        ("", ["Other"] * 30, None, "and 20 more."),
        ("", ["North"], 2, "and 1 more."),
    ],
)
async def test_the_accounts_to_pick_from_are_counted_right(
    account, names, total, ending
):
    listed = [(name, ACCOUNT_ID) for name in names]
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts(*listed, total=total))
        with pytest.raises(BlockExecutionError) as refused:
            await run(CallRailFindCompaniesBlock(), account=account)
    assert str(refused.value).endswith(ending)


async def test_a_name_is_not_trusted_when_not_every_account_was_listed():
    """Another account with that name could be among the rest."""
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts(("North", ACCOUNT_ID), total=251))
        with pytest.raises(BlockExecutionError, match="too many CallRail accounts"):
            await run(CallRailFindCompaniesBlock(), account="North")


async def test_one_listed_account_out_of_more_is_not_taken_for_the_only_one():
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts(("North", ACCOUNT_ID), total=2))
        with pytest.raises(BlockExecutionError, match="reaches several"):
            await run(CallRailFindCompaniesBlock())


async def test_a_long_list_of_accounts_is_cut_short_and_says_so():
    many = [(f"Client {n}", f"ACC{n:032x}") for n in range(12)]
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts(*many))
        with pytest.raises(BlockExecutionError, match="Client 9 .* and 2 more"):
            await run(CallRailFindCompaniesBlock())


async def test_a_key_without_accounts_says_so():
    with fake_callrail() as callrail:
        callrail.on("GET /a.json", accounts())
        with pytest.raises(BlockExecutionError, match="does not reach any"):
            await run(CallRailFindCompaniesBlock())
