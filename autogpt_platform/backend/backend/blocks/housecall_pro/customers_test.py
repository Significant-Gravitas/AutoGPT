from asyncio import Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.blocks.housecall_pro._fake_housecall_test import (
    ADD_ADDRESS,
    ADD_CUSTOMER,
    ADDRESS,
    CUSTOMER,
    CUSTOMERS,
    fake_housecall_pro,
    listing,
    reply,
    run,
)
from backend.blocks.housecall_pro.customers import (
    HousecallProCreateCustomerBlock,
    HousecallProFindCustomersBlock,
)
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

FIND = HousecallProFindCustomersBlock()
CREATE = HousecallProCreateCustomerBlock()
SAM = {"first_name": "Sam", "last_name": "Patel", "phone": "(918) 555-0100"}
HOME = {"street": "123 Main St.", "city": "Tulsa", "state": "OK", "zip_code": "74103"}


async def test_finding_the_only_match_gives_its_id():
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", {**CUSTOMER, "do_not_service": True}))
        found = await run(FIND, search=" patel ", page_size=20)
    assert fake.params(CUSTOMERS) == {
        "q": "patel",
        "page": "1",
        "page_size": "20",
        "sort_by": "created_at",
        "sort_direction": "desc",
        "expand[]": ["do_not_service"],
    }
    assert found["customer_id"] == "cus_1"
    assert found["has_more"] is False
    (customer,) = found["customers"]
    assert customer["name"] == "Sam Patel"
    assert customer["do_not_service"] is True
    assert customer["home_phone"] == ""
    assert customer["addresses"][0]["address"] == "123 Main Street, Tulsa, OK 74103"


async def test_one_match_on_a_page_of_many_is_not_called_the_only_one():
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", CUSTOMER, pages=3, total=3))
        found = await run(FIND, search="patel", page_size=1, page=2)
        last = await run(FIND, search="patel", page_size=1, page=3)
    assert "customer_id" not in found
    assert (found["total_count"], found["has_more"], found["next_page"]) == (3, True, 3)
    assert last["has_more"] is False
    assert "next_page" not in last


async def test_a_customer_with_nothing_but_a_company_is_still_listed():
    bare = {"id": "cus_2", "company": "Main Street Dental", "addresses": None}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", bare))
        found = await run(FIND, search="dental")
    assert found["customers"][0]["name"] == "Main Street Dental"


async def test_a_new_customer_is_added_with_the_address():
    with fake_housecall_pro() as fake:
        fake.on(ADD_CUSTOMER, reply(CUSTOMER, 201))
        saved = await run(CREATE, **SAM, **HOME, email="sam@example.com", unit=" ")
    assert fake.body(ADD_CUSTOMER) == {
        "first_name": "Sam",
        "last_name": "Patel",
        "email": "sam@example.com",
        "mobile_number": "(918) 555-0100",
        "addresses": [
            {
                "street": "123 Main St.",
                "city": "Tulsa",
                "state": "OK",
                "zip": "74103",
                "country": "US",
            }
        ],
    }
    assert (saved["created"], saved["address_id"]) == (True, "adr_1")
    searched = [call["params"].get("q") for call in fake.sent(CUSTOMERS)]
    assert searched == [None, "sam@example.com", "9185550100"]


@pytest.mark.parametrize(
    "given, on_file",
    [
        ({"phone": "+1 918-555-0100"}, {"mobile_number": "9185550100", "email": None}),
        ({"phone": "9185550100"}, {"mobile_number": None, "home_number": "9185550100"}),
        ({"phone": "9185550100"}, {"mobile_number": None, "work_number": "9185550100"}),
        ({"email": "SAM@example.com"}, {"mobile_number": None}),
    ],
    ids=["mobile", "home", "work", "email"],
)
async def test_a_customer_who_is_already_there_is_returned(
    given: dict[str, str], on_file: dict[str, Any]
):
    """The only place they show up is among the latest customers, as when the
    search has not caught up with them yet."""
    with fake_housecall_pro() as fake:
        fake.on(
            CUSTOMERS,
            listing("customers", {**CUSTOMER, **on_file}),
            listing("customers"),
        )
        saved = await run(CREATE, first_name="Samuel", **given)
    assert (saved["customer_id"], saved["created"]) == ("cus_1", False)
    assert "address_id" not in saved
    assert fake.changes() == []


async def test_a_match_far_down_the_search_results_is_found():
    other = {**CUSTOMER, "id": "cus_9", "mobile_number": "9185550199"}
    with fake_housecall_pro() as fake:
        fake.on(
            CUSTOMERS,
            listing("customers", other),
            listing("customers", other, pages=2),
            listing("customers", CUSTOMER, pages=2),
        )
        saved = await run(CREATE, first_name="Sam", phone="9185550100")
    assert saved["customer_id"] == "cus_1"
    assert [call["params"]["page"] for call in fake.sent(CUSTOMERS)] == ["1", "1", "2"]


@pytest.mark.parametrize("marked", [True, False, None])
async def test_a_customer_marked_do_not_service_is_said_to_be(marked: bool | None):
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", {**CUSTOMER, "do_not_service": marked}))
        saved = await run(CREATE, **SAM)
    assert saved["do_not_service"] is bool(marked)


async def test_a_search_for_a_duplicate_that_drags_on_adds_nobody():
    async def never_answers(params: dict[str, Any]) -> dict[str, Any]:
        await Event().wait()
        return {}

    with (
        fake_housecall_pro() as fake,
        patch("backend.blocks.housecall_pro.customers.MAX_CHECK_SECONDS", 0),
    ):
        fake.on(CUSTOMERS, listing("customers"), never_answers)
        with pytest.raises(BlockUnknownError, match="nothing was changed"):
            await run(CREATE, **SAM)
    assert fake.changes() == []


async def test_too_many_similar_customers_adds_nobody():
    other = {**CUSTOMER, "id": "cus_9", "mobile_number": "9185550199"}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", other, pages=500))
        with pytest.raises(BlockExecutionError, match="too many"):
            await run(CREATE, first_name="Sam", phone="9185550100")
    assert fake.changes() == []


async def test_a_match_in_a_search_cut_short_is_not_trusted():
    """A second customer with the same phone could be on a page not read."""
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", CUSTOMER, pages=500))
        with pytest.raises(BlockExecutionError, match="too many"):
            await run(CREATE, **SAM)
    assert fake.changes() == []


async def test_one_persons_mobile_that_is_anothers_home_number_needs_a_choice():
    home = {"mobile_number": None, "home_number": "9185550100"}
    with fake_housecall_pro() as fake:
        fake.on(
            CUSTOMERS,
            listing("customers"),
            listing("customers", CUSTOMER, {**CUSTOMER, **home, "id": "cus_2"}),
        )
        with pytest.raises(BlockExecutionError, match="has 2 customers"):
            await run(CREATE, first_name="Sam", phone="9185550100")
    assert fake.changes() == []


@pytest.mark.parametrize(
    "given, on_file, same",
    [
        ("+1 918 555 0100", "(918) 555-0100", True),
        ("9185550100", "19185550100", True),
        ("+44 20 7946 0958", "2079460958", False),
        ("+44 20 7946 0958", "+44 2079460958", True),
    ],
)
async def test_only_the_north_american_code_can_be_left_out(given, on_file, same):
    customer = {**CUSTOMER, "mobile_number": on_file}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", customer))
        fake.on(f"POST {CUSTOMERS.removeprefix('GET ')}", {**CUSTOMER, "id": "new"})
        saved = await run(CREATE, first_name="Sam", phone=given)
    assert (saved["customer_id"] == "cus_1") is same


async def test_two_customers_sharing_a_phone_need_a_person_to_choose():
    spouse = {**CUSTOMER, "id": "cus_2", "email": "kim@example.com"}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", CUSTOMER, spouse))
        with pytest.raises(BlockExecutionError, match="has 2 customers"):
            await run(CREATE, **SAM)
        saved = await run(CREATE, **SAM, email="kim@example.com")
    assert saved["customer_id"] == "cus_2"
    assert fake.changes() == []


@pytest.mark.parametrize(
    "address",
    [
        HOME,
        {**HOME, "street": "123 MAIN STREET", "zip_code": "74103-1234"},
    ],
)
async def test_an_address_they_already_have_is_not_added_again(address: dict[str, str]):
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", CUSTOMER))
        saved = await run(CREATE, **SAM, **address)
    assert (saved["created"], saved["address_id"]) == (False, "adr_1")
    assert fake.changes() == []


@pytest.mark.parametrize(
    "different",
    [{"unit": "Apt 4"}, {"zip_code": "74104"}, {"street": "125 Main St"}],
    ids=["unit", "zip", "street"],
)
async def test_a_new_address_is_added_to_the_customer(different: dict[str, str]):
    added = {**ADDRESS, "id": "adr_2"}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", CUSTOMER))
        fake.on(ADD_ADDRESS, added)
        saved = await run(CREATE, **SAM, **{**HOME, **different})
    assert (saved["created"], saved["address_id"]) == (False, "adr_2")
    assert [place["id"] for place in saved["customer"]["addresses"]] == [
        "adr_1",
        "adr_2",
    ]
    assert fake.changes() == [ADD_ADDRESS]


@pytest.mark.parametrize(
    "on_file, same", [("OK", True), (None, True), ("Oregon", False), ("MA", False)]
)
async def test_without_a_zip_code_the_state_tells_two_towns_apart(on_file, same):
    place = {**ADDRESS, "zip": None, "state": on_file}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", {**CUSTOMER, "addresses": [place]}))
        fake.on(ADD_ADDRESS, {**ADDRESS, "id": "adr_2"})
        saved = await run(CREATE, **SAM, **HOME)
    assert (saved["address_id"] == "adr_1") is same


async def test_a_billing_address_is_not_taken_for_the_service_address():
    billed = {**CUSTOMER, "addresses": [{**ADDRESS, "type": "billing"}]}
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers", billed))
        fake.on(ADD_ADDRESS, {**ADDRESS, "id": "adr_2"})
        saved = await run(CREATE, **SAM, **HOME)
    assert saved["address_id"] == "adr_2"


@pytest.mark.parametrize(
    "inputs, problem",
    [
        ({"phone": "9185550100"}, "name or company"),
        ({"first_name": "Sam"}, "email or phone"),
        ({"first_name": "Sam", "phone": "n/a"}, "whole phone number"),
        ({"first_name": "Sam", "email": "sam"}, "not an email"),
        ({**SAM, "street": "123 Main St"}, "whole address"),
        ({**SAM, "city": "Tulsa"}, "whole address"),
        ({**SAM, "unit": "4"}, "whole address"),
        ({**SAM, **HOME, "country": ""}, "whole address"),
    ],
)
async def test_missing_details_are_asked_for_before_anything_is_sent(
    inputs: dict[str, str], problem: str
):
    with fake_housecall_pro() as fake:
        with pytest.raises(BlockExecutionError, match=problem):
            await run(CREATE, **inputs)
    assert fake.calls == []


@pytest.mark.parametrize(
    "search, sent",
    [
        ("+1 (918) 555-0100", "9185550100"),
        ("918.555.0100", "9185550100"),
        ("555-0100", "555-0100"),
        ("74103", "74103"),
        ("123 Main St", "123 Main St"),
    ],
)
async def test_a_phone_number_is_searched_without_its_country_code(
    search: str, sent: str
):
    with fake_housecall_pro() as fake:
        fake.on(CUSTOMERS, listing("customers"))
        await run(FIND, search=search)
    assert fake.params(CUSTOMERS)["q"] == sent
