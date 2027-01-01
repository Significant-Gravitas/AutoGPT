"""The blocks as a field-service business uses them, against a mocked Jobber:
find or add a client, pick or add a property, open a request, and read the
client's jobs and invoices."""

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.blocks.jobber._api import JobberError
from backend.blocks.jobber._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.jobber._records import JobberInvoice, JobberJob, JobberProperty
from backend.blocks.jobber.clients import (
    JobberCreateClientBlock,
    JobberCreatePropertyBlock,
    JobberListClientPropertiesBlock,
    JobberSearchClientsBlock,
    _client_input,
    _same_number,
)
from backend.blocks.jobber.work import (
    JobberCreateRequestBlock,
    JobberListClientInvoicesBlock,
    JobberListClientJobsBlock,
)
from backend.util import json
from backend.util.request import HTTPServerError

CLIENT = {
    "id": "client-1",
    "name": "Sam Patel",
    "companyName": None,
    "isLead": True,
    "isArchived": False,
    "balance": 0.0,
    "jobberWebUri": "https://secure.getjobber.com/clients/1",
    "emails": [
        {"address": "old@example.com", "primary": False},
        {"address": "sam@example.com", "primary": True},
    ],
    "phones": [{"number": "(555) 010-0100", "primary": True}],
}
ADDRESS = {
    "street1": "123 Main St",
    "street2": None,
    "city": "Tulsa",
    "province": "OK",
    "postalCode": "74103",
    "country": "US",
}
PROPERTY = {
    "id": "property-1",
    "jobberWebUri": "https://secure.getjobber.com/properties/1",
    "address": ADDRESS,
}
REQUEST = {
    "id": "request-1",
    "title": "Pressure wash driveway",
    "requestStatus": "new",
    "jobberWebUri": "https://secure.getjobber.com/requests/1",
}


def reply(data: dict[str, Any]) -> Mock:
    if "clients" in data:
        # The duplicate check also lists clients added moments ago.
        data = {"recent": {"nodes": []}, **data}
    response = Mock(ok=True, status=200)
    response.content = json.dumps({"data": data}).encode()
    return response


def page(*nodes: dict, cursor: str | None = None) -> dict:
    return {
        "nodes": list(nodes),
        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
    }


def created(field: str, **payload: Any) -> Mock:
    return reply({field: {**payload, "userErrors": []}})


@pytest.fixture
def jobber():
    post = AsyncMock()
    with patch("backend.blocks.jobber._api.Requests", return_value=Mock(post=post)):
        yield post


def sent(post: AsyncMock) -> list[dict[str, Any]]:
    return [call.kwargs["json"] for call in post.await_args_list]


async def run(block, **inputs) -> dict[str, Any]:
    data = block.Input(credentials=TEST_CREDENTIALS_INPUT, **inputs)
    return {
        name: value
        async for name, value in block.run(data, credentials=TEST_CREDENTIALS)
    }


async def test_a_new_lead_becomes_a_client_with_a_service_request(jobber):
    new_client = {
        "id": "client-1",
        "jobberWebUri": CLIENT["jobberWebUri"],
        "clientProperties": {"nodes": [{"id": "property-1"}]},
    }
    jobber.side_effect = [
        reply({"clients": {"nodes": []}}),
        reply({"clients": {"nodes": []}}),
        reply({"clients": {"nodes": []}}),
        created("clientCreate", client=new_client),
        created("requestCreate", request=REQUEST),
    ]

    client = await run(
        JobberCreateClientBlock(),
        first_name="Sam",
        last_name="Patel",
        email="sam@example.com",
        phone="555-010-0100",
        street="123 Main St",
        city="Tulsa",
        province="OK",
        postal_code="74103",
        country="US",
    )
    request = await run(
        JobberCreateRequestBlock(),
        client_id=client["client_id"],
        property_id=client["property_id"],
        title="Pressure wash driveway",
    )

    assert client == {
        "client_id": "client-1",
        "client_url": CLIENT["jobberWebUri"],
        "created": True,
        "property_id": "property-1",
    }
    assert request["request_id"] == "request-1"
    assert request["request"].status == "new"
    by_email, by_phone, by_digits, create, open_request = sent(jobber)
    assert "isArchived: false" in by_email["query"]
    assert by_email["variables"]["search"] == "sam@example.com"
    assert by_phone["variables"]["search"] == "555-010-0100"
    assert by_digits["variables"]["search"] == "5550100100"
    assert create["variables"]["input"] == {
        "firstName": "Sam",
        "lastName": "Patel",
        "emails": [
            {"address": "sam@example.com", "description": "MAIN", "primary": True}
        ],
        "phones": [{"number": "555-010-0100", "description": "MAIN", "primary": True}],
        "properties": [{"address": {k: v for k, v in ADDRESS.items() if v}}],
    }
    assert open_request["variables"] == {
        "input": {
            "clientId": "client-1",
            "title": "Pressure wash driveway",
            "propertyId": "property-1",
        }
    }


EXISTING = {
    "id": "client-1",
    "jobberWebUri": CLIENT["jobberWebUri"],
    "emails": [{"address": "sam@example.com"}],
    "phones": [{"number": "(555) 010-0100"}],
    "clientProperties": {"nodes": [{"id": "p-1"}, {"id": "p-2"}]},
}


@pytest.mark.parametrize(
    "email, phone",
    [("SAM@example.com", ""), ("", "(555) 010-0100")],
    ids=["same email", "same phone"],
)
async def test_a_client_already_in_jobber_is_returned_not_duplicated(
    jobber, email, phone
):
    jobber.return_value = reply({"clients": {"nodes": [EXISTING]}})

    result = await run(
        JobberCreateClientBlock(), first_name="Sam", email=email, phone=phone
    )

    assert result == {
        "client_id": "client-1",
        "client_url": CLIENT["jobberWebUri"],
        "created": False,
    }
    assert all("mutation" not in body["query"] for body in sent(jobber))


async def test_a_phone_written_differently_is_also_searched_for_by_its_digits(
    jobber,
):
    jobber.side_effect = [
        reply({"clients": {"nodes": []}}),
        reply({"clients": {"nodes": [EXISTING]}}),
    ]

    result = await run(
        JobberCreateClientBlock(), first_name="Sam", phone="+1 555 010 0100"
    )

    assert (result["client_id"], result["created"]) == ("client-1", False)
    assert [body["variables"]["search"] for body in sent(jobber)] == [
        "+1 555 010 0100",
        "5550100100",
    ]


async def test_a_search_hit_with_another_number_is_not_taken_for_the_client(jobber):
    other = {**EXISTING, "phones": [{"number": "555-010-9999"}], "emails": []}
    jobber.side_effect = [
        reply({"clients": {"nodes": [other]}}),
        reply({"clients": {"nodes": [other]}}),
        created(
            "clientCreate",
            client={"id": "c", "jobberWebUri": "u", "clientProperties": {"nodes": []}},
        ),
    ]

    result = await run(
        JobberCreateClientBlock(), first_name="Sam", phone="555 010 0100"
    )

    assert (result["client_id"], result["created"]) == ("c", True)


@pytest.mark.parametrize(
    "contact",
    [{"email": "sam@example.com"}, {"phone": "(555) 010-0100"}],
    ids=["email", "phone"],
)
async def test_two_clients_sharing_a_contact_detail_are_not_chosen_between(
    jobber, contact
):
    partner = {**EXISTING, "id": "client-2"}
    jobber.return_value = reply({"clients": {"nodes": [EXISTING, partner]}})

    with pytest.raises(JobberError, match="2 active clients"):
        await run(
            JobberCreateClientBlock(),
            first_name="Sam",
            street="123 Main St",
            **contact,
        )

    assert all("mutation" not in body["query"] for body in sent(jobber))


async def test_a_client_added_moments_ago_is_found_before_jobber_can_search_for_them(
    jobber,
):
    other = {**EXISTING, "id": "client-2", "emails": [], "phones": []}
    jobber.return_value = reply(
        {"clients": {"nodes": []}, "recent": {"nodes": [other, EXISTING]}}
    )

    result = await run(
        JobberCreateClientBlock(), first_name="Sam", email="sam@example.com"
    )

    assert (result["client_id"], result["created"]) == ("client-1", False)
    (body,) = sent(jobber)
    since = datetime.fromisoformat(body["variables"]["since"])
    assert timedelta(0) < datetime.now(timezone.utc) - since < timedelta(minutes=10)


async def test_an_email_and_a_phone_of_different_clients_are_not_chosen_between(jobber):
    by_email = {**EXISTING, "phones": []}
    by_phone = {**EXISTING, "id": "client-2", "emails": []}
    jobber.side_effect = [
        reply({"clients": {"nodes": [by_email]}}),
        reply({"clients": {"nodes": [by_phone]}}),
        reply({"clients": {"nodes": [by_phone]}}),
    ]

    with pytest.raises(JobberError, match="2 active clients"):
        await run(
            JobberCreateClientBlock(),
            first_name="Sam",
            email="sam@example.com",
            phone="(555) 010-0100",
            street="123 Main St",
        )

    assert all("mutation" not in body["query"] for body in sent(jobber))


async def test_the_one_client_with_both_the_email_and_the_phone_is_taken(jobber):
    """Someone who shares a phone with others is still known by their email."""
    partner = {**EXISTING, "id": "client-2", "emails": []}
    jobber.side_effect = [
        reply({"clients": {"nodes": [EXISTING]}}),
        reply({"clients": {"nodes": [partner, EXISTING]}}),
        reply({"clients": {"nodes": [partner, EXISTING]}}),
    ]

    result = await run(
        JobberCreateClientBlock(),
        first_name="Sam",
        email="sam@example.com",
        phone="(555) 010-0100",
    )

    assert (result["client_id"], result["created"]) == ("client-1", False)


async def test_the_same_digits_in_another_country_are_another_number(jobber):
    abroad = {**EXISTING, "phones": [{"number": "+44 555 010 0100"}], "emails": []}
    jobber.side_effect = [
        reply({"clients": {"nodes": [abroad]}}),
        reply({"clients": {"nodes": [abroad]}}),
        created(
            "clientCreate",
            client={"id": "c", "jobberWebUri": "u", "clientProperties": {"nodes": []}},
        ),
    ]

    result = await run(
        JobberCreateClientBlock(), first_name="Sam", phone="+1 555 010 0100"
    )

    assert (result["client_id"], result["created"]) == ("c", True)


@pytest.mark.parametrize(
    "one, other, same",
    [
        ("+1 (555) 010-0100", "555-010-0100", True),
        ("1 555 010 0100", "+15550100100", True),
        ("+44 20 7946 0958", "207-946-0958", False),
        ("+44 20 7946 0958", "+1 207-946-0958", False),
        ("+44 20 7946 0958", "+442079460958", True),
        ("+44 20 7946 0958", "020 7946 0958", True),
        ("+44 (0)20 7946 0958", "020 7946 0958", True),
        ("0061 412 345 678", "0412 345 678", True),
        ("+1 207-946-0958", "020 7946 0958", False),
        ("+1 941 234 5678", "0412 345 678", False),
        ("541-234-5678", "0412 345 678", False),
        ("07312 345 678", "0312 345 678", False),
        ("+44 1245 678910", "02 4567 8910", False),
        ("+353 1 234 56789", "01 234 56789", True),
        ("0100", "555 010 0100", False),
        ("", "", False),
    ],
)
def test_only_a_code_that_can_be_told_apart_may_be_left_out(one, other, same):
    assert _same_number(one, other) is same
    assert _same_number(other, one) is same


async def test_an_existing_client_at_a_new_address_gets_that_address_added(jobber):
    one_old_place = {
        **EXISTING,
        "clientProperties": {"nodes": [{"id": "property-old"}]},
    }
    old_place = {
        **PROPERTY,
        "id": "property-old",
        "address": {**ADDRESS, "street1": "9 Elm St"},
    }
    jobber.side_effect = [
        reply({"clients": {"nodes": [one_old_place]}}),
        reply({"client": {"clientProperties": page(old_place)}}),
        created("propertyCreate", properties=[PROPERTY]),
    ]

    result = await run(
        JobberCreateClientBlock(),
        first_name="Sam",
        email="sam@example.com",
        street="123 Main St",
        city="Tulsa",
        province="OK",
        postal_code="74103",
        country="US",
    )

    assert result == {
        "client_id": "client-1",
        "client_url": CLIENT["jobberWebUri"],
        "created": False,
        "property_id": "property-1",
    }
    _, listed, added = sent(jobber)
    assert listed["variables"]["clientId"] == "client-1"
    assert added["variables"] == {
        "clientId": "client-1",
        "input": {"properties": [{"address": {k: v for k, v in ADDRESS.items() if v}}]},
    }


async def test_an_existing_client_at_an_address_they_have_gets_that_property(jobber):
    other_place = {
        **PROPERTY,
        "id": "property-2",
        "address": {**ADDRESS, "street1": "9 Elm St"},
    }
    jobber.side_effect = [
        reply({"clients": {"nodes": [EXISTING]}}),
        reply({"client": {"clientProperties": page(other_place, PROPERTY)}}),
    ]

    result = await run(
        JobberCreateClientBlock(),
        first_name="Sam",
        email="sam@example.com",
        street="123 main st.",
        postal_code="74103",
    )

    assert result["property_id"] == "property-1"
    assert all("propertyCreate" not in body["query"] for body in sent(jobber))


@pytest.mark.parametrize("city", ["Denver", "Tulsa", ""])
async def test_an_existing_client_given_no_street_gets_no_guessed_property(
    jobber, city
):
    one_place = {**EXISTING, "clientProperties": {"nodes": [{"id": "property-1"}]}}
    jobber.return_value = reply({"clients": {"nodes": [one_place]}})

    result = await run(
        JobberCreateClientBlock(),
        first_name="Sam",
        email="sam@example.com",
        city=city,
    )

    assert "property_id" not in result
    assert all("propertyCreate" not in body["query"] for body in sent(jobber))


@pytest.mark.parametrize(
    "block, inputs",
    [
        (JobberSearchClientsBlock, {"search": "   "}),
        (JobberCreatePropertyBlock, {"client_id": "client-1", "street": "  "}),
        (JobberCreatePropertyBlock, {"client_id": "  ", "street": "123 Main St"}),
        (JobberCreateRequestBlock, {"client_id": "client-1", "title": "  "}),
        (JobberCreateRequestBlock, {"client_id": "  ", "title": "Leak"}),
        (JobberListClientJobsBlock, {"client_id": "  "}),
    ],
    ids=[
        "search",
        "street",
        "property_client",
        "title",
        "request_client",
        "listing_client",
    ],
)
def test_a_blank_required_input_is_refused(block, inputs):
    with pytest.raises(ValueError, match="blank"):
        block.Input(credentials=TEST_CREDENTIALS_INPUT, **inputs)


def test_a_client_needs_a_name_and_a_way_to_reach_them():
    with pytest.raises(ValueError, match="name"):
        JobberCreateClientBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT, email="a@example.com"
        )
    with pytest.raises(ValueError, match="email or phone"):
        JobberCreateClientBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT, company_name="Acme"
        )


async def test_a_new_client_whose_address_did_not_come_back_has_no_property_id(jobber):
    new_client = {
        "id": "client-1",
        "jobberWebUri": CLIENT["jobberWebUri"],
        "clientProperties": {"nodes": []},
    }
    jobber.side_effect = [
        reply({"clients": {"nodes": []}}),
        created("clientCreate", client=new_client),
    ]

    result = await run(
        JobberCreateClientBlock(),
        first_name="Sam",
        email="sam@example.com",
        street="123 Main St",
    )

    assert result == {
        "client_id": "client-1",
        "client_url": CLIENT["jobberWebUri"],
        "created": True,
    }


def test_a_new_client_without_a_street_gets_no_property():
    data = JobberCreateClientBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        first_name="Sam",
        email="sam@example.com",
        city="Tulsa",
    )
    assert "properties" not in _client_input(data, "sam@example.com", "")


async def test_nothing_is_output_when_an_existing_clients_address_is_unclear(jobber):
    denver = {
        **PROPERTY,
        "id": "property-2",
        "address": {**ADDRESS, "city": "Denver", "postalCode": "80202"},
    }
    jobber.side_effect = [
        reply({"clients": {"nodes": [EXISTING]}}),
        reply({"client": {"clientProperties": page(PROPERTY, denver)}}),
    ]
    data = JobberCreateClientBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        first_name="Sam",
        email="sam@example.com",
        street="123 Main St",
    )
    outputs = []

    with pytest.raises(JobberError, match="city and postal code"):
        async for output in JobberCreateClientBlock().run(
            data, credentials=TEST_CREDENTIALS
        ):
            outputs.append(output)

    assert outputs == []


def test_a_blank_first_name_does_not_make_a_named_contact_a_company():
    data = JobberCreateClientBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        first_name=" ",
        last_name="Patel",
        company_name="Acme",
        email="a@example.com",
    )
    assert "isCompany" not in _client_input(data, "a@example.com", "")


async def test_a_company_without_a_contact_name_is_added_as_a_company(jobber):
    jobber.side_effect = [
        reply({"clients": {"nodes": []}}),
        created(
            "clientCreate",
            client={
                "id": "c",
                "jobberWebUri": "u",
                "clientProperties": {"nodes": []},
            },
        ),
    ]

    result = await run(
        JobberCreateClientBlock(), company_name="Acme Rentals", email="ops@acme.test"
    )

    assert "property_id" not in result
    assert sent(jobber)[-1]["variables"]["input"] == {
        "companyName": "Acme Rentals",
        "isCompany": True,
        "emails": [
            {"address": "ops@acme.test", "description": "MAIN", "primary": True}
        ],
    }


async def test_search_reads_contact_details_and_picks_the_only_active_match(jobber):
    archived = {**CLIENT, "id": "client-0", "isArchived": True}
    jobber.return_value = reply({"clients": page(CLIENT, archived)})

    result = await run(JobberSearchClientsBlock(), search="Patel", page_size=5)

    assert result["client_id"] == "client-1"
    found = result["clients"][0]
    assert (found.email, found.phone, found.is_lead) == (
        "sam@example.com",
        "(555) 010-0100",
        True,
    )
    assert sent(jobber)[0]["variables"] == {
        "search": "Patel",
        "first": 5,
        "after": None,
    }


@pytest.mark.parametrize(
    "found, cursor",
    [
        (page(CLIENT, {**CLIENT, "id": "client-2"}), ""),
        (page(CLIENT, cursor="next"), ""),
        (page(CLIENT), "earlier"),
    ],
    ids=["two matches", "more pages", "a later page"],
)
async def test_search_does_not_pick_from_an_ambiguous_result(jobber, found, cursor):
    jobber.return_value = reply({"clients": found})

    result = await run(JobberSearchClientsBlock(), search="Patel", cursor=cursor)

    assert "client_id" not in result


async def test_properties_come_with_a_readable_address(jobber):
    jobber.return_value = reply({"client": {"clientProperties": page(PROPERTY)}})

    result = await run(JobberListClientPropertiesBlock(), client_id="client-1")

    assert result["property_id"] == "property-1"
    assert result["properties"] == [
        JobberProperty(
            id="property-1",
            address="123 Main St, Tulsa, OK 74103, US",
            street1="123 Main St",
            city="Tulsa",
            province="OK",
            postal_code="74103",
            country="US",
            url="https://secure.getjobber.com/properties/1",
        )
    ]


async def test_an_unknown_client_id_says_so(jobber):
    jobber.return_value = reply({"client": None})

    with pytest.raises(JobberError, match="no client with that ID") as caught:
        await run(JobberListClientJobsBlock(), client_id="nope")

    assert caught.value.status_code == 404


async def test_an_address_the_client_already_has_is_not_added_again(jobber):
    jobber.return_value = reply({"client": {"clientProperties": page(PROPERTY)}})

    result = await run(
        JobberCreatePropertyBlock(),
        client_id="client-1",
        street="123 main st.",
        city="Tulsa",
        postal_code="74103",
    )

    assert (result["property_id"], result["created"]) == ("property-1", False)
    jobber.assert_awaited_once()


@pytest.mark.parametrize(
    "on_file, given",
    [("Apt 1", "Apt 2"), ("Apt 1", ""), (None, "Apt 2")],
    ids=["another_unit", "unit_not_given", "unit_not_on_file"],
)
async def test_another_unit_in_the_same_building_is_its_own_property(
    jobber, on_file, given
):
    neighbour = {
        **PROPERTY,
        "id": "property-2",
        "address": {**ADDRESS, "street2": on_file},
    }
    jobber.side_effect = [
        reply({"client": {"clientProperties": page(neighbour)}}),
        created("propertyCreate", properties=[PROPERTY]),
    ]
    result = await run(
        JobberCreatePropertyBlock(),
        client_id="client-1",
        street="123 Main St",
        unit=given,
        postal_code="74103",
    )
    assert (result["property_id"], result["created"]) == ("property-1", True)


@pytest.mark.parametrize(
    "on_file, given",
    [
        ({}, {}),
        ({"postalCode": None}, {"postal_code": "74103"}),
        ({"city": None, "postalCode": None}, {"city": "Tulsa"}),
    ],
    ids=["street_only", "nothing_shared", "street_only_on_file"],
)
async def test_the_clients_only_property_on_that_street_is_taken_for_it(
    jobber, on_file, given
):
    place = {**PROPERTY, "address": {**ADDRESS, **on_file}}
    jobber.return_value = reply({"client": {"clientProperties": page(place)}})

    result = await run(
        JobberCreatePropertyBlock(),
        client_id="client-1",
        street="123 Main St",
        **given,
    )

    assert (result["property_id"], result["created"]) == ("property-1", False)


async def test_a_street_the_client_has_in_two_cities_asks_which(jobber):
    denver = {
        **PROPERTY,
        "id": "property-2",
        "address": {**ADDRESS, "city": "Denver", "postalCode": "80202"},
    }
    jobber.side_effect = [
        reply({"client": {"clientProperties": page(PROPERTY, cursor="more")}}),
        reply({"client": {"clientProperties": page(denver)}}),
    ]

    with pytest.raises(JobberError, match="city and postal code"):
        await run(
            JobberCreatePropertyBlock(), client_id="client-1", street="123 Main St"
        )


async def test_the_same_street_in_another_city_is_its_own_property(jobber):
    denver = {**PROPERTY, "id": "property-2", "address": {**ADDRESS, "city": "Denver"}}
    jobber.side_effect = [
        reply({"client": {"clientProperties": page(denver)}}),
        created("propertyCreate", properties=[PROPERTY]),
    ]

    result = await run(
        JobberCreatePropertyBlock(),
        client_id="client-1",
        street="123 Main St",
        city="Tulsa",
    )

    assert (result["property_id"], result["created"]) == ("property-1", True)


@pytest.mark.parametrize("creating_client", [False, True], ids=["property", "client"])
async def test_an_address_beyond_the_first_page_is_still_found(jobber, creating_client):
    other = {**PROPERTY, "id": "property-2", "address": {**ADDRESS, "street1": "9 Elm"}}
    pages = [
        reply({"client": {"clientProperties": page(other, cursor="more")}}),
        reply({"client": {"clientProperties": page(PROPERTY)}}),
    ]
    address = {"street": "123 Main St", "postal_code": "74103"}
    if creating_client:
        jobber.side_effect = [reply({"clients": {"nodes": [EXISTING]}}), *pages]
        result = await run(
            JobberCreateClientBlock(),
            first_name="Sam",
            email="sam@example.com",
            **address,
        )
    else:
        jobber.side_effect = pages
        result = await run(JobberCreatePropertyBlock(), client_id="client-1", **address)

    assert (result["property_id"], result["created"]) == ("property-1", False)
    assert sent(jobber)[-1]["variables"]["after"] == "more"


@pytest.mark.parametrize(
    "block, inputs, field, payload",
    [
        (
            JobberCreateRequestBlock,
            {"client_id": "client-1", "title": "Leak"},
            "requestCreate",
            {"request": {"id": "request-1"}},
        ),
        (
            JobberCreatePropertyBlock,
            {"client_id": "client-1", "street": "123 Main St"},
            "propertyCreate",
            {"properties": [{"id": "property-1"}]},
        ),
        (
            JobberCreateClientBlock,
            {"first_name": "Sam", "email": "sam@example.com"},
            "clientCreate",
            {"client": None},
        ),
    ],
    ids=["request", "property", "client"],
)
async def test_an_incomplete_reply_to_a_create_says_to_check_jobber_first(
    jobber, block, inputs, field, payload
):
    lookup = {
        "clients": {"nodes": []},
        "client": {"clientProperties": page()},
    }
    answers = [created(field, **payload)]
    if block is not JobberCreateRequestBlock:
        answers.insert(0, reply(lookup))
    jobber.side_effect = answers

    with pytest.raises(HTTPServerError, match="Check Jobber"):
        await run(block(), **inputs)


async def test_a_new_address_is_added_as_a_property(jobber):
    other = {**PROPERTY, "id": "property-2", "address": {**ADDRESS, "street1": "9 Elm"}}
    jobber.side_effect = [
        reply({"client": {"clientProperties": page(other)}}),
        created("propertyCreate", properties=[PROPERTY]),
    ]

    result = await run(
        JobberCreatePropertyBlock(),
        client_id="client-1",
        street="123 Main St",
        city="Tulsa",
        province="OK",
        postal_code="74103",
        country="US",
    )

    assert (result["property_id"], result["created"]) == ("property-1", True)
    assert sent(jobber)[1]["variables"] == {
        "clientId": "client-1",
        "input": {"properties": [{"address": {k: v for k, v in ADDRESS.items() if v}}]},
    }


async def test_a_request_without_a_property_lets_jobber_choose(jobber):
    jobber.return_value = created("requestCreate", request=REQUEST)

    await run(JobberCreateRequestBlock(), client_id="client-1", title="Leak")

    assert sent(jobber)[0]["variables"] == {
        "input": {"clientId": "client-1", "title": "Leak"}
    }


async def test_a_refused_request_reports_jobbers_reason(jobber):
    response = Mock(ok=True, status=200)
    response.content = json.dumps(
        {
            "data": {
                "requestCreate": {
                    "request": None,
                    "userErrors": [{"message": "Property must belong to client"}],
                }
            }
        }
    ).encode()
    jobber.return_value = response

    with pytest.raises(JobberError, match="Property must belong to client"):
        await run(
            JobberCreateRequestBlock(),
            client_id="client-1",
            property_id="property-9",
            title="Leak",
        )


async def test_jobs_come_newest_first_a_page_at_a_time(jobber):
    job = {
        "id": "job-1",
        "jobNumber": 42,
        "title": None,
        "jobStatus": "upcoming",
        "startAt": "2026-04-02T15:00:00Z",
        "endAt": None,
        "completedAt": None,
        "total": 180.0,
        "jobberWebUri": "https://secure.getjobber.com/work_orders/1",
    }
    jobber.return_value = reply({"client": {"jobs": page(job, cursor="c2")}})

    result = await run(
        JobberListClientJobsBlock(), client_id="client-1", page_size=1, cursor="c1"
    )

    assert result == {
        "jobs": [
            JobberJob(
                id="job-1",
                job_number=42,
                status="upcoming",
                start_at="2026-04-02T15:00:00Z",
                total=180.0,
                url="https://secure.getjobber.com/work_orders/1",
            )
        ],
        "next_cursor": "c2",
    }
    body = sent(jobber)[0]
    assert "key: JOB_NUMBER, direction: DESCENDING" in body["query"]
    assert body["variables"] == {"clientId": "client-1", "first": 1, "after": "c1"}


async def test_invoices_come_newest_first_with_what_is_still_owed(jobber):
    invoice = {
        "id": "inv-1",
        "invoiceNumber": "1042",
        "subject": "Sprinkler repair",
        "invoiceStatus": "past_due",
        "issuedDate": "2026-03-02T00:00:00Z",
        "dueDate": "2026-03-16T00:00:00Z",
        "jobberWebUri": "https://secure.getjobber.com/invoices/1",
        "amounts": {"total": 75.5, "invoiceBalance": 40},
    }
    jobber.return_value = reply(
        {"client": {"id": "client-1"}, "invoices": page(invoice, cursor="c2")}
    )

    result = await run(
        JobberListClientInvoicesBlock(), client_id="client-1", cursor="c1"
    )

    assert result == {
        "invoices": [
            JobberInvoice(
                id="inv-1",
                invoice_number="1042",
                subject="Sprinkler repair",
                status="past_due",
                issued_date="2026-03-02T00:00:00Z",
                due_date="2026-03-16T00:00:00Z",
                total=75.5,
                balance=40.0,
                url="https://secure.getjobber.com/invoices/1",
            )
        ],
        "next_cursor": "c2",
    }
    body = sent(jobber)[0]
    assert "filter: { clientId: $clientId }" in body["query"]
    # A draft has no issued date to sort by.
    assert "key: CREATED_AT, direction: DESCENDING" in body["query"]
    assert body["variables"] == {"clientId": "client-1", "first": 20, "after": "c1"}


async def test_invoices_for_an_unknown_client_id_say_so(jobber):
    jobber.return_value = reply({"client": None, "invoices": page()})

    with pytest.raises(JobberError, match="no client with that ID"):
        await run(JobberListClientInvoicesBlock(), client_id="nope")
