"""Finding and adding customers against a fake Clover."""

from typing import Any
from unittest.mock import patch

import pytest

from backend.blocks.clover import _customers
from backend.blocks.clover._config import TEST_CREDENTIALS
from backend.blocks.clover._customers import same_number
from backend.blocks.clover._fake_clover_test import elements, fake_clover, reply, run
from backend.blocks.clover._regions import (
    EUROPE,
    LATIN_AMERICA,
    NORTH_AMERICA,
    country_codes,
)
from backend.blocks.clover.customers import (
    CloverCreateCustomerBlock,
    CloverFindCustomersBlock,
)
from backend.integrations.oauth.server_scoped import SERVER_METADATA_KEY

LIST = "GET /customers"
CREATE = "POST /customers"


def customer(
    id: str, email: str = "", phone: str = "", **fields: Any
) -> dict[str, Any]:
    return {
        "id": id,
        "firstName": "Sam",
        "lastName": "Patel",
        "emailAddresses": elements(*([{"emailAddress": email}] if email else [])),
        "phoneNumbers": elements(*([{"phoneNumber": phone}] if phone else [])),
        **fields,
    }


SAM_EMAIL, SAM_PHONE = "Sam@Example.com", "15550100100"
SAM = customer("SAM", SAM_EMAIL, SAM_PHONE)
KIM = customer("KIM", "kim@example.com", "15550100100", firstName="Kim")


@pytest.fixture
def clover():
    with fake_clover() as fake:
        fake.on_list(LIST)
        fake.on(CREATE, SAM)
        yield fake


async def add_sam(**inputs: Any) -> dict[str, Any]:
    details = {
        "first_name": "Sam",
        "last_name": "Patel",
        "email": "sam@example.com",
        "phone": "(555) 010-0100",
    }
    return await run(CloverCreateCustomerBlock(), **{**details, **inputs})


async def find(**inputs: Any) -> dict[str, Any]:
    return await run(CloverFindCustomersBlock(), **inputs)


async def test_a_new_customer_is_added_with_every_detail(clover):
    clover.on(CREATE, {**SAM, "metadata": {"businessName": "Patel Ltd"}})

    result = await add_sam(company_name="Patel Ltd")

    (call,) = clover.sent(CREATE)
    assert call["json"] == {
        "firstName": "Sam",
        "lastName": "Patel",
        "emailAddresses": [{"emailAddress": "sam@example.com"}],
        "phoneNumbers": [{"phoneNumber": "(555) 010-0100"}],
        "metadata": {"businessName": "Patel Ltd"},
    }
    assert (result["customer_id"], result["created"]) == ("SAM", True)
    assert result["may_be_duplicate"] is False
    assert "not_saved" not in result


async def test_details_left_out_are_not_sent_empty(clover):
    await add_sam(first_name="", last_name=" ", phone="")

    (call,) = clover.sent(CREATE)
    assert call["json"] == {"emailAddresses": [{"emailAddress": "sam@example.com"}]}


async def test_a_detail_clover_did_not_keep_is_reported(clover):
    clover.on(CREATE, customer("SAM", "sam@example.com"))

    assert (await add_sam())["not_saved"] == ["phone"]


async def test_an_existing_customer_is_returned_with_what_was_not_saved(clover):
    clover.on_list(LIST, *[customer(f"OTHER-{n}") for n in range(250)], SAM)

    result = await add_sam(phone="555 010 0999", first_name="Samir")

    assert (result["customer_id"], result["created"]) == ("SAM", False)
    assert result["not_saved"] == ["first name", "phone"]
    assert clover.sent(CREATE) == []


@pytest.mark.parametrize("saved", ["15550100100", "+1 555-010-0100", "5550100100"])
async def test_a_phone_is_recognised_however_it_was_typed(clover, saved):
    clover.on_list(LIST, customer("SAM", phone=saved))

    assert (await add_sam(email=""))["created"] is False


async def test_a_number_from_another_country_is_someone_else(clover):
    clover.on_list(LIST, customer("LONDON", phone="+44 5550100100"))

    result = await add_sam(email="")

    assert (result["customer_id"], result["created"]) == ("SAM", True)


async def test_a_short_number_with_a_leading_zero_is_recognised(clover):
    clover.on_list(LIST, customer("BERLIN", phone="030 123456"))

    outputs = await add_sam(email="", phone="030123456")

    assert (outputs["customer_id"], outputs["created"]) == ("BERLIN", False)
    assert clover.sent(CREATE) == []


async def test_people_sharing_a_phone_are_told_apart_by_email(clover):
    clover.on_list(LIST, KIM, SAM)

    assert (await add_sam())["customer_id"] == "SAM"


async def test_a_customer_clover_finds_by_email_with_the_same_phone_ends_the_search(
    clover,
):
    clover.on_list(LIST, *[customer(f"OTHER-{n}") for n in range(250)], SAM)
    clover.on_search(LIST, "emailAddress=sam@example.com", SAM)

    result = await add_sam()

    assert (result["customer_id"], result["created"]) == ("SAM", False)
    assert result["may_be_duplicate"] is False
    assert clover.filters(LIST) == [["emailAddress=sam@example.com"]]


async def test_an_email_too_many_share_is_not_settled_by_the_first_page(clover):
    """A shop can type one placeholder email for everybody."""
    others = [customer(f"OTHER-{n}", SAM_EMAIL) for n in range(2)]
    everyone = [SAM, *others, customer("TWIN", SAM_EMAIL, SAM_PHONE)]
    clover.on_list(LIST, *everyone)
    clover.on_search(LIST, "emailAddress=sam@example.com", *everyone)

    with (
        patch.object(_customers, "BATCH_SIZE", 2),
        pytest.raises(Exception, match="2 customers with this email or phone"),
    ):
        await add_sam()

    assert clover.sent(CREATE) == []


async def test_an_email_alone_is_still_compared_with_everyone(clover):
    """Clover's search could miss the same email in another spelling."""
    twin = customer("TWIN", "SAM@EXAMPLE.COM")
    clover.on_list(LIST, SAM, twin)
    clover.on_search(LIST, "emailAddress=sam@example.com", SAM)

    with pytest.raises(Exception, match="2 customers with this email or phone"):
        await add_sam(phone="")

    assert clover.sent(CREATE) == []


async def test_an_unclear_match_asks_which_one(clover):
    clover.on_list(LIST, KIM, SAM)

    with pytest.raises(Exception, match="2 customers with this email or phone"):
        await add_sam(email="")

    assert clover.sent(CREATE) == []


async def test_past_the_cap_clovers_own_search_is_used_and_the_doubt_is_told(clover):
    clover.on_list(LIST, *[customer(f"OTHER-{n}") for n in range(5)])

    with (
        patch.object(_customers, "MAX_CHECK_PAGES", 2),
        patch.object(_customers, "BATCH_SIZE", 2),
    ):
        result = await add_sam()

    asked = [filters for filters in clover.filters(LIST) if filters]
    assert asked == [
        ["emailAddress=sam@example.com"],
        ["phoneNumber=(555) 010-0100"],
        ["phoneNumber=5550100100"],
        ["phoneNumber=+5550100100"],
    ]
    assert (result["created"], result["may_be_duplicate"]) == (True, True)


@pytest.mark.parametrize(
    "search", ["emailAddress=sam@example.com", "phoneNumber=5550100100"]
)
async def test_past_the_cap_a_customer_clovers_search_finds_is_returned(clover, search):
    clover.on_list(LIST, *[customer(f"OTHER-{n}") for n in range(5)])
    email, phone = (SAM_EMAIL, "") if "email" in search else ("", SAM_PHONE)
    clover.on_search(LIST, search, customer("SAM", email, phone))

    with (
        patch.object(_customers, "MAX_CHECK_PAGES", 2),
        patch.object(_customers, "BATCH_SIZE", 2),
    ):
        result = await add_sam()

    assert (result["customer_id"], result["created"]) == ("SAM", False)
    assert result["may_be_duplicate"] is True
    assert clover.sent(CREATE) == []


async def test_past_the_cap_an_email_alone_is_searched_for_too(clover):
    clover.on_list(LIST, *[customer(f"OTHER-{n}") for n in range(5)])
    clover.on_search(LIST, "emailAddress=sam@example.com", SAM)

    with (
        patch.object(_customers, "MAX_CHECK_PAGES", 2),
        patch.object(_customers, "BATCH_SIZE", 2),
    ):
        result = await add_sam(phone="")

    assert (result["customer_id"], result["may_be_duplicate"]) == ("SAM", True)


async def test_a_match_found_among_too_many_may_not_be_the_only_one(clover):
    others = [customer(f"OTHER-{n}") for n in range(5)]
    clover.on_list(LIST, customer("SAM", SAM_EMAIL), *others)

    with (
        patch.object(_customers, "MAX_CHECK_PAGES", 2),
        patch.object(_customers, "BATCH_SIZE", 2),
    ):
        result = await add_sam()

    assert (result["customer_id"], result["created"]) == ("SAM", False)
    assert result["may_be_duplicate"] is True


async def test_a_failed_check_adds_nobody(clover):
    clover._lists.pop(LIST)
    clover.on(LIST, elements(KIM), reply({}, 500))

    with pytest.raises(Exception, match="Clover's API failed"):
        await add_sam()

    assert clover.sent(CREATE) == []


@pytest.mark.parametrize(
    "inputs, problem",
    [
        ({"email": " ", "phone": ""}, "email or phone"),
        ({"phone": "010-0100"}, "whole phone number"),
        ({"first_name": "S" * 65}, "64"),
    ],
)
async def test_a_customer_clover_could_not_take_is_refused_first(
    clover, inputs, problem
):
    with pytest.raises(Exception, match=problem):
        await add_sam(**inputs)

    assert clover.calls == []


async def test_a_refused_customer_says_what_to_check(clover):
    clover.on(CREATE, reply({"message": "Invalid email"}, 400))

    with pytest.raises(Exception, match="Check that the email address"):
        await add_sam()


@pytest.mark.parametrize(
    "inputs, ids",
    [
        ({"name": "kim PATEL"}, ["KIM"]),
        ({"name": "bakery"}, ["CO"]),
        ({"email": "@EXAMPLE.com"}, ["SAM", "KIM"]),
        ({"phone": "+1 (555) 010-0100"}, ["SAM", "KIM"]),
        ({"phone": "0200"}, ["CO"]),
        ({"phone": "5550100100", "email": "kim"}, ["KIM"]),
        ({}, ["SAM", "KIM", "CO"]),
    ],
)
async def test_customers_are_found_by_what_is_given(clover, inputs, ids):
    company = customer(
        "CO",
        phone="5550100200",
        firstName=None,
        lastName=None,
        emailAddresses=None,
        metadata={"businessName": "Main St Bakery", "note": None},
    )
    clover.on_list(LIST, SAM, KIM, company)

    found = await find(**inputs)

    assert [c["id"] for c in found["customers"]] == ids
    assert found.get("customer_id") == (ids[0] if len(ids) == 1 else None)


async def test_the_list_goes_page_by_page(clover):
    clover.on_list(LIST, *[customer(f"C-{n}") for n in range(3)])

    first = await find(page_size=2)
    second = await find(page_size=2, cursor=first["next_cursor"])

    ids = [c["id"] for c in first["customers"] + second["customers"]]
    assert ids == ["C-0", "C-1", "C-2"]
    assert (first["has_more"], second["has_more"]) == (True, False)
    # One customer on the last page is not the only match.
    assert "customer_id" not in second


async def test_a_long_search_stops_and_says_there_is_more(clover):
    clover.on_list(LIST, *[customer(f"C-{n}") for n in range(4100)])

    first = await find(name="nobody")
    second = await find(name="nobody", cursor=first["next_cursor"])

    assert (first["customers"], first["has_more"]) == ([], True)
    assert first["next_cursor"] == "4000"
    assert second["has_more"] is False


@pytest.mark.parametrize(
    "inputs, problem",
    [({"phone": "abc"}, "digits"), ({"cursor": "x"}, "next_cursor")],
)
async def test_a_search_that_makes_no_sense_is_refused(clover, inputs, problem):
    with pytest.raises(Exception, match=problem):
        await find(**inputs)


@pytest.mark.parametrize(
    "server, one, other, same",
    [
        (EUROPE, "+44 20 7946 0958", "020 7946 0958", True),
        (EUROPE, "+44 (0)20 7946 0958", "020 7946 0958", True),
        (EUROPE, "00353 20 912 3456", "020 912 3456", True),
        (EUROPE, "+1 555 010 0100", "555 010 0100", False),
        (NORTH_AMERICA, "+44 20 7946 0958", "20 7946 0958", False),
        (NORTH_AMERICA, "+15550100100", "+445550100100", False),
        (NORTH_AMERICA, "+555010010", "1555010010", False),
        (NORTH_AMERICA, "5550100100", "5550100101", False),
        (NORTH_AMERICA, "0100", "5550100100", False),
        (NORTH_AMERICA, "", "", False),
        (LATIN_AMERICA, "+54 9 11 5550 0100", "11 5550 0100", True),
        ("", "+1 555 010 0100", "555 010 0100", False),
    ],
)
def test_numbers_match_with_or_without_a_country_code_of_the_region(
    server, one, other, same
):
    credentials = TEST_CREDENTIALS.model_copy(
        update={"metadata": {SERVER_METADATA_KEY: server}}
    )
    codes = country_codes(credentials)

    assert same_number(one, other, codes) is same
    assert same_number(other, one, codes) is same
