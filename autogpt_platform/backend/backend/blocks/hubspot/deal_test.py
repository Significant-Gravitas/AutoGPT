from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from pytest_mock import MockerFixture

from backend.blocks._base import Block
from backend.blocks.hubspot._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.hubspot.deal import (
    DEFAULT_DEAL_PROPERTIES,
    HubSpotAssociateDealBlock,
    HubSpotDealBlock,
    HubSpotDealPipelinesBlock,
    HubSpotDealStage,
    HubSpotGetDealBlock,
    HubSpotSearchDealsBlock,
)
from backend.util.request import HTTPClientError

DEALS = "https://api.hubapi.com/crm/v3/objects/deals"


@pytest.fixture
def hubspot(mocker: MockerFixture):
    """Answers the patched ``Requests().request`` with ``body``, expecting ``method``."""
    requests = mocker.patch("backend.blocks.hubspot.deal.Requests").return_value

    def respond(method: str, body: dict[str, Any]) -> AsyncMock:
        response = Mock()
        response.json.return_value = body
        requests.request = AsyncMock(return_value=response)
        requests.request.expected_method = method.upper()
        return requests.request

    return respond


@pytest.mark.parametrize(
    ("inputs", "method", "url", "status"),
    [
        ({"operation": "create"}, "post", DEALS, "created"),
        ({"operation": "update", "deal_id": "123"}, "patch", f"{DEALS}/123", "updated"),
    ],
)
async def test_create_and_update_send_the_properties(
    hubspot, inputs, method, url, status
):
    request = hubspot(method, {"id": "123"})
    deal_data = {"dealname": "Acme renewal", "amount": "5000", "dealstage": "s1"}

    outputs = await _run(HubSpotDealBlock(), deal_data=deal_data, **inputs)

    sent_url, kwargs = _sent(request)
    assert sent_url == url
    assert kwargs["json"] == {"properties": deal_data}
    assert outputs == {"deal": {"id": "123"}, "status": status}


@pytest.mark.parametrize(
    ("inputs", "match"),
    [
        ({"operation": "update"}, "Set deal_id"),
        # Create is the default, so an update that leaves it must not duplicate a deal.
        ({"operation": "create", "deal_id": "123"}, "operation to update"),
    ],
    ids=["update-without-id", "create-with-id"],
)
async def test_a_deal_id_that_does_not_fit_the_operation_sends_nothing(
    hubspot, inputs, match
):
    request = hubspot("patch", {})

    with pytest.raises(ValueError, match=match):
        await _run(HubSpotDealBlock(), deal_data={"amount": "1"}, **inputs)

    request.assert_not_awaited()


async def test_get_asks_for_associations_and_lists_each_record_once(hubspot):
    request = hubspot(
        "get",
        {
            "id": "123",
            "properties": {"dealname": "Acme renewal"},
            "associations": {
                "companies": {
                    "results": [
                        {"id": "7", "type": "deal_to_company"},
                        {"id": "7", "type": "deal_to_company_unlabeled"},
                    ]
                },
                "contacts": {"results": [{"id": "3", "type": "deal_to_contact"}]},
            },
        },
    )

    outputs = await _run(HubSpotGetDealBlock(), deal_id="123", properties=["amount"])

    sent_url, kwargs = _sent(request)
    assert sent_url == f"{DEALS}/123"
    assert kwargs["params"] == {
        "properties": "amount",
        "associations": "contacts,companies",
    }
    assert outputs["contact_ids"] == ["3"]
    assert outputs["company_ids"] == ["7"]
    assert outputs["status"] == "retrieved"


@pytest.mark.parametrize(
    ("after", "sent"),
    [
        ("MTAw", "MTAw"),
        ("MC0xNy0xMjAyMjQ4NzcxMg%3D%3D", "MC0xNy0xMjAyMjQ4NzcxMg=="),
    ],
    ids=["plain-cursor", "encoded-cursor"],
)
async def test_get_reads_the_association_pages_past_the_first(hubspot, after, sent):
    request = hubspot(
        "get",
        {
            "id": "123",
            "associations": {
                "contacts": {
                    "results": [{"id": "3", "type": "deal_to_contact"}],
                    "paging": {"next": {"after": after}},
                }
            },
        },
    )
    rest = Mock()
    rest.json.return_value = {"results": [{"id": "4", "type": "deal_to_contact"}]}
    request.side_effect = [request.return_value, rest]

    outputs = await _run(HubSpotGetDealBlock(), deal_id="123")

    assert outputs["contact_ids"] == ["3", "4"]
    assert request.await_args.args == ("GET", f"{DEALS}/123/associations/contacts")
    assert request.await_args.kwargs["params"] == {"after": sent}


@pytest.mark.parametrize(
    ("block", "inputs"),
    [
        (HubSpotGetDealBlock, {"deal_id": "1/../../companies/2"}),
        (HubSpotGetDealBlock, {"deal_id": ".."}),
        (HubSpotGetDealBlock, {"deal_id": ""}),
        (HubSpotAssociateDealBlock, {"deal_id": "9", "object_id": ".."}),
    ],
    ids=["path", "dot-dot", "empty", "associate-object"],
)
async def test_an_id_that_is_not_a_number_sends_nothing(hubspot, block, inputs):
    request = hubspot("get", {"id": "2"})

    with pytest.raises(ValueError, match="record ID"):
        await _run(block(), **inputs)

    request.assert_not_awaited()


@pytest.mark.parametrize(
    ("inputs", "body", "response", "next_after"),
    [
        (
            {},
            {"filterGroups": [], "properties": DEFAULT_DEAL_PROPERTIES, "limit": 100},
            {"total": 1, "results": [{"id": "1"}]},
            "",
        ),
        (
            {
                "query": "acme",
                "pipeline_id": "default",
                "stage_id": "s1",
                "filters": [
                    {"propertyName": "amount", "operator": "GT", "value": "10"}
                ],
                "sort_by": "closedate",
                "sort_direction": "ASCENDING",
                "properties": ["dealname"],
                "limit": 2,
                "after": "2",
            },
            {
                "filterGroups": [
                    {
                        "filters": [
                            {"propertyName": "amount", "operator": "GT", "value": "10"},
                            {
                                "propertyName": "pipeline",
                                "operator": "EQ",
                                "value": "default",
                            },
                            {
                                "propertyName": "dealstage",
                                "operator": "EQ",
                                "value": "s1",
                            },
                        ]
                    }
                ],
                "properties": ["dealname"],
                "limit": 2,
                "query": "acme",
                "sorts": [{"propertyName": "closedate", "direction": "ASCENDING"}],
                "after": "2",
            },
            {
                "total": 5,
                "results": [{"id": "3"}, {"id": "4"}],
                "paging": {"next": {"after": "4"}},
            },
            "4",
        ),
    ],
    ids=["nothing set", "every input set"],
)
async def test_search_sends_one_group_of_filters_and_pages_on(
    hubspot, inputs, body, response, next_after
):
    request = hubspot("post", response)

    outputs = await _run(HubSpotSearchDealsBlock(), **inputs)

    sent_url, kwargs = _sent(request)
    assert sent_url == f"{DEALS}/search"
    assert kwargs["json"] == body
    assert outputs == {
        "deals": response["results"],
        "total": response["total"],
        "next_after": next_after,
        "status": "retrieved",
    }


async def test_search_sends_six_filters_counting_pipeline_and_stage(hubspot):
    request = hubspot("post", {"total": 0, "results": []})

    await _run(
        HubSpotSearchDealsBlock(),
        pipeline_id="default",
        stage_id="s1",
        filters=_amount_filters(4),
    )

    _, kwargs = _sent(request)
    assert len(kwargs["json"]["filterGroups"][0]["filters"]) == 6


async def test_search_refuses_a_seventh_filter_before_sending(hubspot):
    # HubSpot answers 7 filters in one group with a 400.
    request = hubspot("post", {"total": 0, "results": []})

    with pytest.raises(ValueError, match="at most 6 filters .* this one has 7"):
        await _run(
            HubSpotSearchDealsBlock(),
            pipeline_id="default",
            stage_id="s1",
            filters=_amount_filters(5),
        )

    request.assert_not_awaited()


@pytest.mark.parametrize(
    ("block", "inputs"),
    [
        (HubSpotGetDealBlock, {"deal_id": "123"}),
        (HubSpotDealBlock, {"operation": "update", "deal_id": "123"}),
    ],
    ids=["get", "update"],
)
async def test_a_deal_hubspot_does_not_have_is_named_not_shown_as_its_404_page(
    hubspot, block, inputs
):
    request = hubspot("get", {})
    # HubSpot's 404 for a missing deal is an HTML page.
    page = b"<html><head><title>Error 404 Not Found</title></head></html>"
    request.side_effect = HTTPClientError("HTTP 404 Error: Not Found", 404, page)

    with pytest.raises(ValueError) as caught:
        await _run(block(), **inputs)

    assert str(caught.value) == "HubSpot has no deal 123 (it may have been deleted)"


async def test_other_http_errors_still_surface_as_hubspot_sent_them(hubspot):
    request = hubspot("get", {})
    request.side_effect = HTTPClientError("HTTP 403 Error: Forbidden", 403, b"{}")

    with pytest.raises(HTTPClientError, match="403"):
        await _run(HubSpotGetDealBlock(), deal_id="123")


@pytest.mark.parametrize(
    ("block", "inputs", "retried"),
    [
        (HubSpotGetDealBlock, {"deal_id": "1"}, True),
        (HubSpotSearchDealsBlock, {"query": "acme"}, True),
        (HubSpotDealPipelinesBlock, {}, True),
        (HubSpotDealBlock, {"deal_data": {"dealname": "Acme"}}, False),
        (HubSpotDealBlock, {"operation": "update", "deal_id": "1"}, False),
        (HubSpotAssociateDealBlock, {"deal_id": "1", "object_id": "2"}, False),
    ],
    ids=["get", "search", "pipelines", "create", "update", "associate"],
)
async def test_reads_retry_throttling_and_writes_never_do(
    mocker: MockerFixture, block, inputs, retried
):
    requests_cls = mocker.patch("backend.blocks.hubspot.deal.Requests")
    response = Mock()
    response.json.return_value = {
        "id": "1",
        "status": "COMPLETE",
        "results": [],
        "total": 0,
    }
    requests_cls.return_value.request = AsyncMock(return_value=response)

    await _run(block(), **inputs)

    # A retried create or association could run twice in HubSpot.
    expected = {"retry_max_attempts": 3} if retried else {}
    assert [c.kwargs for c in requests_cls.call_args_list] == [expected]


@pytest.mark.parametrize("object_type", ["contact", "company"])
async def test_associate_creates_the_default_association(hubspot, object_type):
    result = {"status": "COMPLETE", "results": [{"from": {"id": "9"}}], "numErrors": 0}
    request = hubspot("put", result)

    outputs = await _run(
        HubSpotAssociateDealBlock(),
        deal_id="9",
        object_type=object_type,
        object_id="42",
    )

    sent_url, _ = _sent(request)
    assert sent_url == (
        "https://api.hubapi.com/crm/v4/objects/deal/9/associations/default/"
        f"{object_type}/42"
    )
    assert outputs == {"association": result, "status": "associated"}


@pytest.mark.parametrize(
    "result",
    [
        {"status": "COMPLETE", "numErrors": 1, "errors": [{"message": "no"}]},
        {"status": "PENDING", "numErrors": 0},
    ],
    ids=["errors", "not-complete"],
)
async def test_associate_fails_when_hubspot_does_not_complete_it(hubspot, result):
    hubspot("put", result)

    with pytest.raises(ValueError, match="did not associate"):
        await _run(HubSpotAssociateDealBlock(), deal_id="9", object_id="42")


async def test_pipelines_are_listed_with_one_row_per_stage(hubspot):
    pipelines = [
        {
            "id": "default",
            "label": "Sales",
            "stages": [
                {
                    "id": "s1",
                    "label": "Qualified",
                    "displayOrder": 0,
                    "metadata": {"probability": "0.2", "isClosed": "false"},
                },
                {
                    "id": "s2",
                    "label": "Closed won",
                    "displayOrder": 1,
                    "metadata": {"probability": "1.0", "isClosed": "true"},
                },
            ],
        },
        {"id": "p2", "label": "Renewals", "stages": [{"id": "r1", "label": "Open"}]},
    ]
    request = hubspot("get", {"results": pipelines})

    outputs = await _run(HubSpotDealPipelinesBlock())

    sent_url, _ = _sent(request)
    assert sent_url == "https://api.hubapi.com/crm/v3/pipelines/deals"
    assert outputs["pipelines"] == pipelines
    assert outputs["stages"] == [
        HubSpotDealStage(
            pipeline_id="default",
            pipeline_label="Sales",
            stage_id="s1",
            stage_label="Qualified",
            display_order=0,
            probability=0.2,
            is_closed=False,
        ),
        HubSpotDealStage(
            pipeline_id="default",
            pipeline_label="Sales",
            stage_id="s2",
            stage_label="Closed won",
            display_order=1,
            probability=1.0,
            is_closed=True,
        ),
        HubSpotDealStage(
            pipeline_id="p2",
            pipeline_label="Renewals",
            stage_id="r1",
            stage_label="Open",
            display_order=0,
            probability=None,
            is_closed=None,
        ),
    ]


async def _run(block: Block, **inputs: Any) -> dict[str, Any]:
    input_data = block.input_schema(credentials=TEST_CREDENTIALS_INPUT, **inputs)
    return {
        name: value
        async for name, value in block.run(input_data, credentials=TEST_CREDENTIALS)
    }


def _sent(request: AsyncMock) -> tuple[str, dict[str, Any]]:
    """The one request a block sent, after checking its method and token."""
    request.assert_awaited_once()
    assert request.await_args is not None
    method, url = request.await_args.args
    assert method == request.expected_method
    kwargs = request.await_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer mock-hubspot-access-token"
    return url, kwargs


def _amount_filters(count: int) -> list[dict[str, str]]:
    return [
        {"propertyName": "amount", "operator": "GT", "value": str(i)}
        for i in range(count)
    ]
