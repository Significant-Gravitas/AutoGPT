import runpy
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import SecretStr, ValidationError

from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials, BlockEffect
from backend.sdk.registry import AutoRegistry
from backend.util.exceptions import BlockExecutionError
from backend.util.request import Response, ResponseTooLargeError

from . import entities, opportunities

KEY = "sample-sam-key"
CREDENTIALS = APIKeyCredentials(provider="sam_gov", api_key=SecretStr(KEY))
META = {"id": CREDENTIALS.id, "provider": "sam_gov", "type": "api_key"}
DATES = {"posted_from": "2026-02-01", "posted_to": "2026-03-02"}
UEI = "ABCD1234EF56"
NOTICE_ID = "7f9ac32e90394512b6678ae12758723f"


@pytest.fixture
def get(mocker):
    return mocker.patch("backend.util.request.Requests.get", new_callable=AsyncMock)


def reply(payload: dict, status: int = 200):
    response = Mock(spec=Response, status=status, ok=status == 200)
    response.json.return_value = payload
    return response


async def execute(block, **inputs):
    assert block.effect == BlockEffect.READ
    return {
        k: v
        async for k, v in block.execute(
            {"credentials": META, **inputs},
            execution_context=ExecutionContext(),
            credentials=CREDENTIALS,
        )
    }


def test_a_server_key_never_becomes_a_shared_credential(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("SAM_GOV_API_KEY", "server-key-must-not-be-shared")
    monkeypatch.setattr(AutoRegistry, "_providers", {})
    monkeypatch.setattr(AutoRegistry, "_default_credentials", [])
    monkeypatch.setattr(AutoRegistry, "_api_key_mappings", {})

    runpy.run_path(str(Path(__file__).with_name("_api.py")))

    provider = AutoRegistry.get_provider("sam_gov")
    assert provider is not None
    assert provider.supported_auth_types == {"api_key"}
    assert provider.default_credentials == []
    assert AutoRegistry.get_all_credentials() == []
    assert "sam_gov" not in AutoRegistry._api_key_mappings


async def test_find_a_set_aside_and_continue_without_repeating_the_first_page(get):
    notice = {
        "noticeId": NOTICE_ID,
        "title": "Replace a water heater",
        "typeOfSetAside": "SBA",
        "typeOfSetAsideDescription": "Total Small Business Set-Aside (FAR 19.5)",
        "responseDeadLine": "2026-03-10T12:00:00-05:00",
        "fullParentPathName": "Agency.Office",
        "naicsCode": "238220",
        "uiLink": "https://unrelated.example/?api_key=" + KEY,
        "pointOfContact": [{"email": "internal@example.org"}],
    }
    get.side_effect = [
        reply(
            {"totalRecords": 2, "limit": 1, "offset": 0, "opportunitiesData": [notice]}
        ),
        reply(
            {
                "totalRecords": 2,
                "limit": 1,
                "offset": 1,
                "opportunitiesData": [
                    {**notice, "noticeId": "f" * 32, "title": "Pump repair"}
                ],
            }
        ),
    ]
    inputs = dict(**DATES, state="tx", naics="238220", set_aside="SBA", page_size=1)
    block = opportunities.SamGovSearchOpportunitiesBlock()
    first = await execute(block, **inputs)
    url = get.call_args.args[0]
    assert url == "https://api.sam.gov/opportunities/v2/search"
    assert get.call_args.kwargs["allow_redirects"] is False
    assert get.call_args.kwargs["params"] == {
        "api_key": KEY,
        "postedFrom": "02/01/2026",
        "postedTo": "03/02/2026",
        "state": "TX",
        "ncode": "238220",
        "typeOfSetAside": "SBA",
        "limit": 1,
        "offset": 0,
    }
    assert first["total_records"] == 2
    result = first["notices"][0]
    assert result.title == notice["title"]
    assert result.deadline == notice["responseDeadLine"]
    assert result.set_aside == "SBA"
    assert result.set_aside_description == notice["typeOfSetAsideDescription"]
    assert result.url == f"https://sam.gov/opp/{NOTICE_ID}/view"
    assert KEY not in str(first)
    assert "internal@example.org" not in str(first)
    second = await execute(block, page=first["next_page"], **inputs)
    assert get.call_args.kwargs["params"]["offset"] == 1
    assert second["notices"][0].title == "Pump repair"
    assert "next_page" not in second


async def test_a_full_year_range_is_accepted(get):
    get.return_value = reply({"totalRecords": 0, "opportunitiesData": []})
    await execute(
        opportunities.SamGovSearchOpportunitiesBlock(),
        posted_from="2025-03-01",
        posted_to="2026-03-01",
    )
    params = get.call_args.kwargs["params"]
    assert (params["postedFrom"], params["postedTo"]) == ("03/01/2025", "03/01/2026")


@pytest.mark.parametrize(
    "payload, status",
    [
        ({"totalRecords": 0, "opportunitiesData": []}, 200),
        ({"message": "No Data found"}, 404),
        ({}, 404),
    ],
)
async def test_no_matching_notices(get, payload, status):
    get.return_value = reply(payload, status)
    out = await execute(opportunities.SamGovSearchOpportunitiesBlock(), **DATES)
    assert out == {"notices": [], "total_records": 0}


def test_the_documented_set_aside_field_names_are_read():
    notice = opportunities.Opportunity.model_validate(
        {
            "noticeId": NOTICE_ID,
            "title": "Mow a federal campus",
            "setAsideCode": "HZC",
            "setAside": "Historically Underutilized Business (HUBZone) Set-Aside",
        }
    )
    assert notice.set_aside == "HZC"
    assert notice.set_aside_description == (
        "Historically Underutilized Business (HUBZone) Set-Aside"
    )


async def test_a_missing_entity_endpoint_is_an_error_not_an_unregistered_business(
    get,
):
    get.return_value = reply({}, 404)
    with pytest.raises(BlockExecutionError, match="HTTP 404"):
        await execute(entities.SamGovGetRegistrationBlock(), uei=UEI)


def entity(uei=UEI, public="Y", status="Expired"):
    return {
        "entityRegistration": {
            "ueiSAM": uei,
            "legalBusinessName": "Example Pump Company",
            "registrationStatus": status,
            "registrationExpirationDate": "2026-02-01",
            "ueiStatus": "Active",
            "publicDisplayFlag": public,
        },
        "coreData": {"financialInformation": "must not leave the response"},
    }


@pytest.mark.parametrize("status", ["Active", "Expired"])
async def test_read_registration_for_a_single_public_entity(get, status):
    get.return_value = reply({"totalRecords": 1, "entityData": [entity(status=status)]})
    out = await execute(entities.SamGovGetRegistrationBlock(), uei=UEI.lower())
    assert get.call_args.args == ("https://api.sam.gov/entity-information/v4/entities",)
    assert get.call_args.kwargs["params"] == {
        "ueiSAM": UEI,
        "includeSections": "entityRegistration",
        "api_key": KEY,
    }
    assert out == {
        "found": True,
        "legal_name": "Example Pump Company",
        "registration_status": status,
        "expiration_date": "2026-02-01",
    }
    assert "financialInformation" not in str(out)


OPTED_OUT = {
    "entityRegistration": {
        "legalBusinessName": "This entity has opted out of public search.",
        "publicDisplayFlag": "N",
    }
}


@pytest.mark.parametrize(
    "items",
    [[], [entity(public="N")], [entity(uei="OTHER1234567")], [OPTED_OUT]],
    ids=["no_record", "not_public", "other_uei", "opted_out_placeholder"],
)
async def test_no_public_match_does_not_assert_registration_or_disclose_data(
    get, items
):
    get.return_value = reply({"entityData": items})
    assert await execute(entities.SamGovGetRegistrationBlock(), uei=UEI) == {
        "found": False
    }


@pytest.mark.parametrize(
    "invalid",
    [
        {"posted_to": "2026-01-01"},
        {"posted_to": "2027-02-02"},
        {"state": "any"},
        {"naics": "12.5"},
        {"set_aside": "small business"},
        {"notice_type": "f"},
        {"page_size": 1001},
        {"page": -1},
    ],
)
def test_invalid_filters_do_not_spend_a_request(invalid):
    with pytest.raises(ValidationError):
        opportunities.SamGovSearchOpportunitiesBlock.Input.model_validate(
            {"credentials": META, **DATES, **invalid}
        )


@pytest.mark.parametrize("uei", ["", UEI + ",123", "*", "abc&defghi12"])
def test_only_one_exact_uei_can_be_requested(uei):
    with pytest.raises(ValidationError):
        entities.SamGovGetRegistrationBlock.Input(credentials=META, uei=uei)


@pytest.mark.parametrize(
    "status, message",
    [
        (200, "unreadable|invalid"),
        (302, "HTTP 302"),
        (400, "Check the filters"),
        (401, "rejected the API key"),
        (403, "rejected the API key"),
        (429, "daily request limit"),
        (503, "HTTP 503"),
    ],
)
async def test_bad_response_never_becomes_empty_results_or_exposes_key(
    get, status, message
):
    get.return_value = reply({"message": KEY}, status)
    with pytest.raises(BlockExecutionError, match=message) as caught:
        await execute(opportunities.SamGovSearchOpportunitiesBlock(), **DATES)
    assert KEY not in str(caught.value)
    assert get.await_count == 1


@pytest.mark.parametrize("status", [429, 503])
async def test_a_throttled_call_is_sent_once_and_never_retried(mocker, status):
    send = mocker.patch(
        "backend.util.request.Requests._request",
        new_callable=AsyncMock,
        return_value=reply({}, status),
    )
    wait = mocker.patch("backend.util.request.sleep", new_callable=AsyncMock)
    with pytest.raises(BlockExecutionError):
        await execute(opportunities.SamGovSearchOpportunitiesBlock(), **DATES)
    assert send.await_count == 1
    wait.assert_not_awaited()


async def test_unparseable_body_is_reported_without_its_text(get):
    response = reply({}, 200)
    response.json.side_effect = ValueError(f"bad json near {KEY}")
    get.return_value = response
    with pytest.raises(BlockExecutionError, match="unreadable") as caught:
        await execute(entities.SamGovGetRegistrationBlock(), uei=UEI)
    assert KEY not in str(caught.value)


SEARCH = (opportunities.SamGovSearchOpportunitiesBlock, DATES)
LOOKUP = (entities.SamGovGetRegistrationBlock, {"uei": UEI})


@pytest.mark.parametrize("block, inputs", [SEARCH, LOOKUP], ids=["search", "lookup"])
@pytest.mark.parametrize(
    "payload",
    [None, [], {"totalRecords": 2}, {"error": "backend unavailable"}],
    ids=["null", "list", "no_data_member", "error_envelope"],
)
async def test_a_success_without_its_data_list_is_an_error(get, block, inputs, payload):
    get.return_value = reply(payload)
    with pytest.raises(BlockExecutionError, match="unreadable|invalid"):
        await execute(block(), **inputs)


async def test_an_empty_gateway_404_is_an_outage_not_an_empty_search(get):
    response = reply({}, 404)
    response.json.side_effect = ValueError("empty body")
    get.return_value = response
    with pytest.raises(BlockExecutionError, match="HTTP 404"):
        await execute(opportunities.SamGovSearchOpportunitiesBlock(), **DATES)


async def test_a_public_match_without_its_status_is_an_error(get):
    record = entity()
    del record["entityRegistration"]["registrationStatus"]
    get.return_value = reply({"entityData": [record]})
    with pytest.raises(BlockExecutionError, match="incomplete registration"):
        await execute(entities.SamGovGetRegistrationBlock(), uei=UEI)


async def test_a_match_without_an_expiry_date_leaves_it_out(get):
    record = entity(status="Active")
    del record["entityRegistration"]["registrationExpirationDate"]
    get.return_value = reply({"entityData": [record]})
    out = await execute(entities.SamGovGetRegistrationBlock(), uei=UEI)
    assert out["found"] is True
    assert "expiration_date" not in out


async def test_an_oversized_page_asks_for_a_smaller_page_size(get):
    get.side_effect = ResponseTooLargeError(1024)
    with pytest.raises(BlockExecutionError, match="smaller page size"):
        await execute(opportunities.SamGovSearchOpportunitiesBlock(), **DATES)


async def test_transport_error_discards_the_request_url(get):
    get.side_effect = TimeoutError(f"https://api.sam.gov/?api_key={KEY}")
    with pytest.raises(BlockExecutionError, match="SAM.gov") as caught:
        await execute(entities.SamGovGetRegistrationBlock(), uei=UEI)
    assert KEY not in str(caught.value)


async def test_a_connection_for_another_provider_is_refused(get):
    other = APIKeyCredentials(provider="tavily", api_key=SecretStr(KEY))
    with pytest.raises(ValueError, match="SAM.gov connection"):
        await entities.SamGovGetRegistrationBlock.request(
            other, "entity-information/v4/entities", {"ueiSAM": UEI}
        )
    get.assert_not_awaited()
