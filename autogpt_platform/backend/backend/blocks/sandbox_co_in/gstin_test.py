"""Looking up GSTINs, against the replies in Sandbox's API reference."""

import pytest

from backend.blocks.sandbox_co_in._errors import SandboxError
from backend.blocks.sandbox_co_in._fake_sandbox_test import (
    SIGN_IN,
    envelope,
    fake_sandbox,
    refusal,
    reply,
    run,
    service_fault,
)
from backend.blocks.sandbox_co_in.gstin import (
    _TEST_TAXPAYER,
    FindIndiaGSTINsByPANBlock,
    LookUpIndiaGSTINBlock,
)

SEARCH = "POST /gst/compliance/public/gstin/search"
BY_PAN = "POST /gst/compliance/public/pan/search"

# Sandbox's "200 Success" example: https://developer.sandbox.co.in/api-reference/gst/compliance/endpoints/public/search_gstin
REGISTERED = {
    "data": {
        "adadr": [],
        "ctb": "Proprietorship",
        "ctj": "RANGE-DED8",
        "ctjCd": "YT0804",
        "cxdt": "",
        "dty": "Regular",
        "einvoiceStatus": "No",
        "gstin": "29AFSPB9500E1ZY",
        "lgnm": "Vicky Pvt Ltd",
        "lstupdt": "18/10/2019",
        "nba": ["Supplier of Services"],
        "pradr": {
            "addr": {
                "bnm": "Wellington New Place, Prestige Shantiniketan",
                "bno": "26666, Block 77",
                "dst": "Bengaluru Urban",
                "flno": "Level 05",
                "geocodelvl": "NA",
                "landMark": "",
                "lg": "",
                "loc": "Bangalore",
                "locality": "",
                "lt": "",
                "pncd": "560048",
                "st": "Whitefield Main Road, Near ITPL",
                "stcd": "Karnataka",
            },
            "ntr": "Supplier of Services",
        },
        "rgdt": "18/10/2019",
        "stj": "LGSTO 036 - Bengaluru",
        "stjCd": "KA119",
        "sts": "Active",
        "tradeNam": "Vicky Pvt Ltd",
    },
    "status_cd": "1",
}
# The "200 Cancelled GSTIN" example, cut to what differs.
CANCELLED = {
    "data": {
        "ctb": "Partnership",
        "cxdt": "26/06/2023",
        "dty": "Regular",
        "gstin": "36AEOFS9999J1ZI",
        "lgnm": "ACCOUNTS CONSULTANCY",
        "sts": "Cancelled",
        "tradeNam": "ACCOUNTS CONSULTANCY",
        "adadr": None,
        "nba": None,
    },
    "status_cd": "1",
}
NOT_FOUND = {
    "error": {"error_cd": "FO8000", "message": "No records found"},
    "status_cd": "0",
}


async def look_up(gstin: str = "29AFSPB9500E1ZY", **inputs: object) -> dict:
    return await run(LookUpIndiaGSTINBlock(), gstin=gstin, **inputs)


async def test_a_registration_comes_back_in_plain_words():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope(REGISTERED))
        outputs = await look_up(" 29afspb9500e1zy ")
    assert sandbox.only(SEARCH)["json"] == {"gstin": "29AFSPB9500E1ZY"}
    assert outputs == {
        "found": True,
        "active": True,
        "status": "Active",
        "legal_name": "Vicky Pvt Ltd",
        "trade_name": "Vicky Pvt Ltd",
        "taxpayer": _TEST_TAXPAYER.model_dump(),
    }


async def test_a_cancelled_registration_says_when():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope(CANCELLED))
        outputs = await look_up("36AEOFS9999J1ZI")
    assert (outputs["active"], outputs["status"]) == (False, "Cancelled")
    assert outputs["taxpayer"]["cancelled_on"] == "2023-06-26"
    assert outputs["taxpayer"]["additional_places"] == []
    assert outputs["taxpayer"]["principal_place"] is None


async def test_a_gstin_with_no_registration_is_an_answer_not_an_error():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope(NOT_FOUND))
        outputs = await look_up("07CQZCD1111I4Z7")
    # Every plain output still goes out, so the steps wired to them run.
    assert outputs == {
        "found": False,
        "active": False,
        "status": "",
        "legal_name": "",
        "trade_name": "",
    }


@pytest.mark.parametrize(
    "answer",
    [
        envelope({"status_cd": "1"}),
        {"code": 200, "timestamp": 1, "transaction_id": "t"},
    ],
    ids=["no registration in GSTN's reply", "no data in Sandbox's reply"],
)
async def test_a_reply_with_nothing_in_it_is_not_read_as_no_registration(
    answer: dict,
):
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, answer)
        with service_fault(502, "could not be read"):
            await look_up()


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"lgnm": "Vicky Pvt Ltd", "sts": "Active"},
        {"gstin": "29AFSPB9500E1ZY", "lgnm": "Vicky Pvt Ltd"},
        {"gstin": "-", "sts": "NA"},
    ],
    ids=["empty", "no gstin", "no status", "placeholders only"],
)
async def test_a_record_that_names_no_registration_is_not_read_as_found(
    record: dict,
):
    # Only GSTN's FO8000 means "not found"; a success with blanks means neither.
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope({"status_cd": "1", "data": record}))
        with service_fault(502, "could not be read"):
            await look_up()


async def test_another_refusal_from_the_gst_network_is_passed_on():
    gstn_down = {
        "error": {"error_cd": "SWEB_9035", "message": "Try later"},
        "status_cd": "0",
    }
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope(gstn_down))
        with pytest.raises(
            ValueError, match=r"refused the request: Try later \(SWEB_9035\)"
        ):
            await look_up()


async def test_a_gst_network_refusal_never_repeats_the_key():
    # The key run into the word before it, which only the key itself matches.
    echoed = {
        "error": {"error_cd": "SWEB_1", "message": "apikey_test_mock refused"},
        "status_cd": "0",
    }
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope(echoed))
        with pytest.raises(ValueError, match=r"api\[hidden\] refused") as failed:
            await look_up()
    assert "key_test_mock" not in str(failed.value)


async def test_a_cached_answer_is_asked_for_when_accepted():
    with fake_sandbox() as sandbox:
        sandbox.on(SEARCH, envelope(REGISTERED))
        await look_up(accept_cached=True)
    assert sandbox.only(SEARCH)["headers"]["x-accept-cache"] == "true"


async def test_a_refused_key_still_offers_a_reconnect_from_a_block_run():
    with fake_sandbox() as sandbox:
        sandbox.on(SIGN_IN, reply(refusal(401, "Unauthorized"), 401))
        with pytest.raises(ValueError, match="did not accept this API key") as failed:
            await look_up()
    assert isinstance(failed.value.__cause__, SandboxError)
    assert failed.value.__cause__.status_code == 401


async def test_a_typo_is_caught_without_signing_in():
    with fake_sandbox() as sandbox:
        with pytest.raises(ValueError, match="is not a GSTIN"):
            await look_up("29AFSPB9500E1Z")
    assert sandbox.calls == []


# The shape of Sandbox's "200 Success" example for a PAN search, with two
# registrations and made-up names.
UNDER_PAN = [
    {
        "data": {
            "cxdt": "-",
            "dty": "Regular",
            "gstin": "33GSPTN9771G1ZR",
            "lgnm": "SAMPLE TRADER",
            "lstupdt": "11/09/2017",
            "sts": "Cancelled",
            "tradeNam": "SAMPLE GAS CENTRE",
        },
        "gstin": "33GSPTN9771G1ZR",
    },
    {
        "data": {
            "ctb": "Proprietorship",
            "dty": "Regular",
            "gstin": "33GSPTN9771G3ZP",
            "lgnm": "Adaequare TN TaxPayer 1 Ltd",
            "rgdt": "01/04/2016",
            "stj": "ADYAR",
            "sts": "Active",
            "tradeNam": "Adaequare TN TaxPayer 1 Ltd",
        },
        "gstin": "33GSPTN9771G3ZP",
    },
]


async def find(pan: str = "GSPTN9771G", state_code: str = "33") -> dict:
    return await run(FindIndiaGSTINsByPANBlock(), pan=pan, state_code=state_code)


@pytest.mark.parametrize(
    "answer",
    [UNDER_PAN, {"status_cd": "1", "data": UNDER_PAN}],
    ids=["the list alone", "the list inside GSTN's reply"],
)
async def test_a_pan_lists_its_registrations_in_the_state(answer: object):
    with fake_sandbox() as sandbox:
        sandbox.on(BY_PAN, envelope(answer))
        outputs = await find(" gsptn9771g ", "33")
    sent = sandbox.only(BY_PAN)
    assert (sent["json"], sent["params"]) == (
        {"pan": "GSPTN9771G"},
        {"state_code": "33"},
    )
    registrations = outputs["registrations"]
    assert [(r["gstin"], r["status"]) for r in registrations] == [
        ("33GSPTN9771G1ZR", "Cancelled"),
        ("33GSPTN9771G3ZP", "Active"),
    ]
    assert registrations[0]["cancelled_on"] == ""
    assert registrations[1]["registered_on"] == "2016-04-01"


@pytest.mark.parametrize(
    "item",
    [
        {"gstin": "33GSPTN9771G3ZP", "data": {"lgnm": "SAMPLE TRADER"}},
        {"data": {"gstin": "33GSPTN9771G3ZP", "lgnm": "SAMPLE TRADER"}},
        {"gstin": "33GSPTN9771G3ZP", "data": {"gstin": None, "lgnm": "SAMPLE"}},
        {"gstin": "33GSPTN9771G3ZP", "data": None},
    ],
    ids=["outside", "inside", "outside when inside is null", "no data"],
)
async def test_a_registration_is_named_by_its_gstin_from_either_side(item: dict):
    with fake_sandbox() as sandbox:
        sandbox.on(BY_PAN, envelope([item]))
        outputs = await find()
    assert [r["gstin"] for r in outputs["registrations"]] == ["33GSPTN9771G3ZP"]


@pytest.mark.parametrize(
    "item",
    [
        {"data": {"lgnm": "SAMPLE TRADER", "sts": "Active"}},
        {"gstin": "", "data": {"gstin": None, "lgnm": "SAMPLE TRADER"}},
        {"gstin": None, "data": None},
    ],
    ids=["no gstin", "empty gstins", "nothing at all"],
)
async def test_a_registration_without_its_gstin_is_not_read(item: dict):
    # Never a registration with no GSTIN, even beside one that has it.
    with fake_sandbox() as sandbox:
        sandbox.on(BY_PAN, envelope([UNDER_PAN[0], item]))
        with service_fault(502, "could not be read"):
            await find()


async def test_a_pan_with_no_registrations_gives_an_empty_list():
    with fake_sandbox() as sandbox:
        sandbox.on(
            BY_PAN, envelope({"error_code": "NOGSTIN", "message": "No records found"})
        )
        assert await find(state_code="7") == {"registrations": []}
    assert sandbox.only(BY_PAN)["params"] == {"state_code": "07"}


@pytest.mark.parametrize(
    "code",
    ["96", "97", "99"],
    ids=["other country", "other territory", "centre jurisdiction"],
)
async def test_a_special_state_code_is_searched_as_it_is(code: str):
    with fake_sandbox() as sandbox:
        sandbox.on(BY_PAN, envelope(UNDER_PAN))
        await find(state_code=code)
    assert sandbox.only(BY_PAN)["params"] == {"state_code": code}


async def test_a_refused_pan_search_says_why():
    with fake_sandbox() as sandbox:
        sandbox.on(BY_PAN, envelope({"error_code": "SWEB_1", "message": "Bad state"}))
        with pytest.raises(ValueError, match=r"Bad state \(SWEB_1\)"):
            await find()
