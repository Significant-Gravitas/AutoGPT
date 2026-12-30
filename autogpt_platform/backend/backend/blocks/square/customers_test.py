"""Finding and adding customers, and picking the location, against a fake Square."""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from backend.blocks.square._customers import same_number
from backend.blocks.square._fake_square_test import (
    LOCATION,
    SECOND_LOCATION,
    fake_square,
    refusal,
    run,
)
from backend.blocks.square.customers import (
    SquareCreateCustomerBlock,
    SquareFindCustomersBlock,
)
from backend.blocks.square.locations import SquareListLocationsBlock

SEARCH = "POST /v2/customers/search"
CREATE = "POST /v2/customers"
NOW = datetime(2026, 11, 2, 15, 30, tzinfo=timezone.utc)
SAM = {
    "id": "CUST-SAM",
    "given_name": "Sam",
    "family_name": "Patel",
    "email_address": "Sam@Example.com",
    "phone_number": "+15550100100",
    "created_at": "2026-11-02T15:30:00Z",
    "version": 0,
}
KIM = {
    **SAM,
    "id": "CUST-KIM",
    "given_name": "Kim",
    "email_address": "kim@example.com",
}


@pytest.fixture
def square():
    with (
        fake_square() as fake,
        patch("backend.blocks.square.customers.utc_now", return_value=NOW),
    ):
        yield fake


async def add_sam(node_exec_id: str = "run-1", **inputs):
    details = {
        "first_name": "Sam",
        "last_name": "Patel",
        "email": "sam@example.com",
        "phone": "(555) 010-0100",
    }
    return await run(SquareCreateCustomerBlock(), node_exec_id, **{**details, **inputs})


async def test_the_only_active_location_is_named(square):
    closed = {**SECOND_LOCATION, "status": "INACTIVE"}
    square.on("GET /v2/locations", {"locations": [closed, LOCATION]})

    found = await run(SquareListLocationsBlock())

    assert [place["name"] for place in found["locations"]] == [
        "Mall Kiosk",
        "Main Street",
    ]
    assert found["location_id"] == "LOC-MAIN"


async def test_several_active_locations_leave_the_choice_open(square):
    square.on("GET /v2/locations", {"locations": [LOCATION, SECOND_LOCATION]})

    assert "location_id" not in await run(SquareListLocationsBlock())


async def test_a_new_customer_is_looked_for_by_email_and_phone_then_added(square):
    square.on(SEARCH, {})
    square.on(CREATE, {"customer": SAM})

    result = await add_sam()

    assert [call["json"]["query"]["filter"] for call in square.sent(SEARCH)] == [
        {"email_address": {"exact": "sam@example.com"}},
        {"phone_number": {"fuzzy": "550100100"}},
    ]
    (created,) = square.sent(CREATE)
    assert created["json"].pop("idempotency_key")
    assert created["json"] == {
        "given_name": "Sam",
        "family_name": "Patel",
        "email_address": "sam@example.com",
        "phone_number": "(555) 010-0100",
    }
    assert (result["customer_id"], result["created"]) == ("CUST-SAM", True)
    assert "not_saved" not in result


async def test_an_existing_customer_is_returned_with_what_was_not_saved(square):
    square.on(SEARCH, {"customers": [SAM]}, {})

    result = await add_sam(phone="555 010 0999", first_name="Samir")

    assert (result["customer_id"], result["created"]) == ("CUST-SAM", False)
    assert result["not_saved"] == ["first name", "phone"]
    assert square.sent(CREATE) == []


async def test_a_loose_phone_match_is_not_taken_for_the_customer(square):
    square.on(SEARCH, {"customers": [{**KIM, "phone_number": "+15550100100222"}]})
    square.on(CREATE, {"customer": SAM})

    assert (await add_sam(email=""))["created"] is True


async def test_people_sharing_a_phone_are_told_apart_by_email(square):
    square.on(SEARCH, {"customers": [SAM]}, {"customers": [KIM, SAM]})

    assert (await add_sam())["customer_id"] == "CUST-SAM"


async def test_every_page_of_matches_is_read_before_one_is_taken(square):
    square.on(SEARCH, {"customers": [SAM], "cursor": "page-2"}, {"customers": [KIM]})

    with pytest.raises(Exception, match="2 customers with this email or phone"):
        await add_sam(email="")

    assert [call["json"].get("cursor") for call in square.sent(SEARCH)] == [
        None,
        "page-2",
    ]
    assert square.sent(CREATE) == []


async def test_matches_without_end_add_no_one(square):
    square.on(SEARCH, {"customers": [], "cursor": "more"})

    with pytest.raises(Exception, match="too many customers like this one"):
        await add_sam()

    assert square.sent(CREATE) == []


async def test_an_unclear_match_changes_nothing_and_asks(square):
    square.on(SEARCH, {"customers": [KIM, SAM]})

    with pytest.raises(Exception, match="2 customers with this email or phone"):
        await add_sam(email="")

    assert square.sent(CREATE) == []


async def test_a_second_run_in_the_same_minute_does_not_add_a_duplicate(square):
    """Square's search can take a minute to list a new customer, so the second
    run finds nobody, and only its repeated key stops a second record."""
    earlier = {**SAM, "created_at": "2026-11-02T15:29:30Z"}
    square.on(SEARCH, {})
    square.on(CREATE, {"customer": earlier})

    with patch(
        "backend.blocks.square.customers.utc_now",
        return_value=NOW - timedelta(seconds=30),
    ):
        first = await add_sam("run-1", email="sam@example.com")
    second = await add_sam("run-2", email=" SAM@example.com")

    assert first["created"] is True
    # Square refuses a repeated key unless the rest is the same too.
    one, again = (call["json"] for call in square.sent(CREATE))
    assert one == again
    assert first["customer_id"] == second["customer_id"]
    assert second["created"] is False


@pytest.mark.parametrize(
    "phones",
    [("", "555 010 0100"), ("555 010 0100", ""), ("555 010 0100", "+15550100100")],
)
async def test_an_email_is_one_customer_whatever_the_phone(square, phones):
    """Square refuses a repeated key whose details differ, so the second run
    asks to be run again instead of adding the person twice."""
    square.on(SEARCH, {})
    square.on(CREATE, {"customer": SAM}, refusal("IDEMPOTENCY_KEY_REUSED"))

    await add_sam("run-1", phone=phones[0])
    with pytest.raises(Exception, match="Wait a minute, then run this again"):
        await add_sam("run-2", phone=phones[1])

    first, second = (call["json"]["idempotency_key"] for call in square.sent(CREATE))
    assert first == second


async def test_without_an_email_the_phone_tells_customers_apart(square):
    square.on(SEARCH, {})
    square.on(CREATE, {"customer": SAM})

    for phone in ("555 010 0100", "+1 (555) 010-0100", "555 010 0999"):
        await add_sam(email="", phone=phone)

    keys = [call["json"]["idempotency_key"] for call in square.sent(CREATE)]
    assert keys[0] == keys[1] != keys[2]


async def test_a_different_contact_gets_its_own_key(square):
    square.on(SEARCH, {})
    square.on(CREATE, {"customer": SAM})

    await add_sam()
    await add_sam(email="other@example.com")

    one, other = (call["json"]["idempotency_key"] for call in square.sent(CREATE))
    assert one != other


async def test_a_contact_added_moments_ago_with_other_details_is_explained(square):
    square.on(SEARCH, {})
    square.on(CREATE, refusal("IDEMPOTENCY_KEY_REUSED"))

    with pytest.raises(Exception, match="Wait a minute, then run this again"):
        await add_sam(first_name="Samir")


@pytest.mark.parametrize(
    "inputs, problem",
    [
        ({"email": "", "phone": ""}, "email or phone"),
        ({"phone": "010-0100"}, "whole phone number"),
    ],
)
async def test_a_customer_nobody_could_recognise_later_is_refused(
    square, inputs, problem
):
    with pytest.raises(Exception, match=problem):
        await add_sam(**inputs)

    assert square.calls == []


@pytest.mark.parametrize(
    "given, stored, same",
    [
        ("(555) 010-0100", "+1 555-010-0100", True),
        ("+44 20 7946 0958", "020 7946 0958", True),
        ("06 12 34 56 78", "+33612345678", True),
        ("+15550100100", "+445550100100", False),
        ("0015550100100", "+15550100100", True),
        ("0015550100100", "+915550100100", False),
        ("555-010-0100", "555-010-0101", False),
        ("030 123456", "030123456", True),
        ("0100", "5550100100", False),
        ("5550100100", "", False),
        ("", "", False),
    ],
)
def test_numbers_match_however_they_are_written(given, stored, same):
    assert same_number(given, stored) is same


async def test_finding_by_email_and_phone_is_left_to_square(square):
    square.on(SEARCH, {"customers": [SAM]})

    found = await run(SquareFindCustomersBlock(), email="sam", phone="0100")

    (call,) = square.sent(SEARCH)
    assert call["json"] == {
        "limit": 50,
        "query": {
            "filter": {
                "email_address": {"fuzzy": "sam"},
                "phone_number": {"fuzzy": "0100"},
            }
        },
    }
    assert (found["customer_id"], found["has_more"]) == ("CUST-SAM", False)


async def test_finding_by_name_reads_on_until_there_is_a_match(square):
    square.on(SEARCH, {"customers": [KIM], "cursor": "page-2"}, {"customers": [SAM]})

    found = await run(SquareFindCustomersBlock(), name="patel SAM", page_size=1)

    assert [c["id"] for c in found["customers"]] == ["CUST-SAM"]
    assert [call["json"].get("cursor") for call in square.sent(SEARCH)] == [
        None,
        "page-2",
    ]


async def test_a_page_of_customers_hands_over_its_cursor(square):
    square.on(SEARCH, {"customers": [SAM], "cursor": "page-3"})

    found = await run(SquareFindCustomersBlock(), page_size=1, cursor="page-2")

    (call,) = square.sent(SEARCH)
    assert call["json"] == {"limit": 1, "cursor": "page-2"}
    assert (found["has_more"], found["next_cursor"]) == (True, "page-3")
    # One on this page is not the only one.
    assert "customer_id" not in found
