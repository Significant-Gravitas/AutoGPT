"""Get New Facebook Leads: every lead once, whatever happens between two checks."""

import random
from typing import Any

import pytest

from backend.blocks.facebook._api import MAX_LIST_PAGES
from backend.blocks.facebook._config import TEST_CREDENTIALS
from backend.blocks.facebook._fake_facebook_test import (
    BOTH_PAGES,
    CAFE,
    NOON,
    PAGE,
    PAGES,
    FakeFacebook,
    fake_facebook,
    listing,
    moment,
    refusal,
    run,
)
from backend.blocks.facebook.leads import MAX_FORMS, FacebookGetNewLeadsBlock
from backend.util import json
from backend.util.exceptions import BlockExecutionError

FORMS = "GET /101/leadgen_forms"
QUOTE_FORM = {"id": "501", "name": "Free quote"}
WEDDING_FORM = {"id": "502", "name": "Wedding flowers"}


def lead(lead_id: int, at: int, **fields: Any) -> dict[str, Any]:
    return {"id": str(lead_id), "created_time": moment(at), **fields}


def serve_leads(facebook: FakeFacebook, form_id: str, leads: list[Any]) -> None:
    """Newest first, a hundred at a time, from the time the filter names."""

    def answer(request: dict[str, Any]) -> object:
        params = request["params"]
        [rule] = json.loads(params["filtering"])
        assert (rule["field"], rule["operator"]) == (
            "time_created",
            "GREATER_THAN_OR_EQUAL",
        )
        rows = sorted(leads, key=lambda row: row["created_time"], reverse=True)
        rows = [row for row in rows if row["created_time"] >= moment(rule["value"])]
        return listing(rows, params.get("after"), int(params["limit"]))

    facebook.serve(f"GET /{form_id}/leads", answer)


@pytest.fixture
def quote_leads():
    """The leads on the Page's only form. A test adds to them as time goes by."""
    leads: list[dict[str, Any]] = []
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM])
        serve_leads(facebook, "501", leads)
        yield leads


async def check(
    checkpoint: str = "", credentials: Any = TEST_CREDENTIALS, **inputs: Any
) -> tuple[list[str], str, bool]:
    found = await run(
        FacebookGetNewLeadsBlock(), credentials, checkpoint=checkpoint, **inputs
    )
    ids = [record["id"] for record in found["leads"][0]]
    assert found.get("lead_id", []) == ids
    [after], [more] = found["checkpoint"], found["has_more"]
    return ids, after, more


async def test_leads_in_the_same_second_each_come_once(quote_leads: list[Any]):
    quote_leads += [lead(n, NOON - 60) for n in (1, 2, 3)]
    first, checkpoint, more = await check(limit=2)
    assert (first, more) == (["1", "2"], True)

    quote_leads.append(lead(4, NOON - 60))
    second, checkpoint, more = await check(checkpoint)
    assert (second, more) == (["3", "4"], False)

    assert await check(checkpoint) == ([], checkpoint, False)


async def test_a_limit_leaves_the_newest_for_the_next_check(quote_leads: list[Any]):
    quote_leads += [lead(n, NOON - 1000 + n) for n in range(1, 6)]
    seen, checkpoint, more = [], "", True
    while more:
        ids, checkpoint, more = await check(checkpoint, limit=2)
        seen.append(ids)
    assert seen == [["1", "2"], ["3", "4"], ["5"]]


async def test_a_limit_that_just_fits_leaves_nothing(quote_leads: list[Any]):
    quote_leads += [lead(n, NOON - 60 + n) for n in (1, 2)]
    ids, _, more = await check(limit=2)
    assert (ids, more) == (["1", "2"], False)


async def test_every_page_of_results_is_read(quote_leads: list[Any]):
    quote_leads += [lead(n, NOON - 1000 + n) for n in range(1, 251)]
    ids, _, more = await check(limit=500)
    assert ids == [str(n) for n in range(1, 251)]
    assert not more


async def test_a_lead_facebook_shows_late_is_not_missed(quote_leads: list[Any]):
    quote_leads.append(lead(2, NOON - 60))
    _, checkpoint, _ = await check()
    quote_leads.append(lead(1, NOON - 300))
    ids, checkpoint, _ = await check(checkpoint)
    assert ids == ["1"]
    assert (await check(checkpoint))[0] == []


async def test_a_run_that_saved_nothing_gets_the_same_leads_again(
    quote_leads: list[Any],
):
    quote_leads += [lead(n, NOON - 60 + n) for n in (1, 2, 3)]
    assert (await check())[0] == (await check())[0] == ["1", "2", "3"]


async def test_leads_a_stopped_run_did_handle_are_left_out(quote_leads: list[Any]):
    quote_leads += [lead(n, NOON - 60 + n) for n in (1, 2, 3)]
    ids, checkpoint, _ = await check(handled_ids=["1", " 3 "])
    assert ids == ["2"]
    assert (await check(checkpoint))[0] == []


async def test_a_handled_lead_does_not_use_up_the_limit(quote_leads: list[Any]):
    quote_leads += [lead(n, NOON - 60 + n) for n in (1, 2, 3)]
    ids, checkpoint, more = await check(handled_ids=["1"], limit=1)
    assert (ids, more) == (["2"], True)
    assert (await check(checkpoint))[0] == ["3"]


@pytest.mark.parametrize("seed", range(20))
async def test_every_lead_comes_exactly_once(quote_leads: list[Any], seed: int):
    """Leads arrive in clumps, some shown minutes late, and checks stop at a limit."""
    chance = random.Random(seed)
    made = 0
    seen: list[str] = []
    checkpoint = ""
    for step in range(30):
        for _ in range(chance.choice([0, 0, 1, 2, 7])):
            made += 1
            late = chance.choice([0, 0, 0, 90, 240])
            quote_leads.append(lead(made, NOON + step * 60 - late))
        ids, checkpoint, _ = await check(checkpoint, limit=chance.choice([1, 3, 50]))
        seen += ids
    more = True
    while more:
        ids, checkpoint, more = await check(checkpoint, limit=5)
        seen += ids
    assert sorted(map(int, seen)) == list(range(1, made + 1))


async def test_the_first_check_leaves_out_old_leads(quote_leads: list[Any]):
    hour = 3600
    quote_leads += [lead(1, NOON - 25 * hour), lead(2, NOON - 23 * hour)]
    assert (await check())[0] == ["2"]
    assert (await check(first_check_hours=26))[0] == ["1", "2"]


async def test_nothing_new_keeps_the_place(quote_leads: list[Any]):
    _, checkpoint, _ = await check()
    quote_leads.append(lead(1, NOON - 60))
    assert (await check(checkpoint))[0] == ["1"]


async def test_a_lead_says_who_asked_for_what_and_where():
    answers = [
        {"name": "full_name", "values": ["Sam Patel"]},
        {"name": "email", "values": ["sam@example.com"]},
        {"name": "phone_number", "values": ["+15550100"]},
        {"name": "which_flowers?", "values": ["Roses", "Lilies"]},
        {"name": "notes", "values": None},
    ]
    row = lead(
        1,
        NOON - 60,
        form_id="501",
        ad_id="901",
        campaign_id="801",
        field_data=answers,
        custom_disclaimer_responses=[
            {"checkbox_key": "ok_to_text", "is_checked": "1"},
            {"checkbox_key": "newsletter", "is_checked": ""},
        ],
    )
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM])
        serve_leads(facebook, "501", [row])
        found = await run(FacebookGetNewLeadsBlock())
    assert found["lead"] == [
        {
            "id": "1",
            "created_at": "2026-12-20T11:59:00Z",
            "name": "Sam Patel",
            "email": "sam@example.com",
            "phone": "+15550100",
            "answers": {
                "full_name": "Sam Patel",
                "email": "sam@example.com",
                "phone_number": "+15550100",
                "which_flowers?": "Roses, Lilies",
                "notes": "",
            },
            "consents": {"ok_to_text": True, "newsletter": False},
            "form_id": "501",
            "form_name": "Free quote",
            "ad_id": "901",
            "campaign_id": "801",
        }
    ]


async def test_first_and_last_name_questions_make_a_name():
    fields = [
        {"name": "first_name", "values": ["Sam"]},
        {"name": "last_name", "values": ["Patel"]},
        {"name": "work_email", "values": ["sam@work.example"]},
    ]
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM])
        serve_leads(facebook, "501", [lead(1, NOON - 60, field_data=fields)])
        [found] = (await run(FacebookGetNewLeadsBlock()))["lead"]
    assert (found["name"], found["email"]) == ("Sam Patel", "sam@work.example")
    assert (found["phone"], found["ad_id"]) == ("", "")


async def test_leads_of_every_form_come_in_one_order():
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM, WEDDING_FORM], size=1)
        serve_leads(facebook, "501", [lead(1, NOON - 90), lead(3, NOON - 30)])
        serve_leads(facebook, "502", [lead(2, NOON - 60)])
        ids, _, _ = await check()
        assert ids == ["1", "2", "3"]


@pytest.mark.parametrize("form", ["wedding FLOWERS", " 502 "])
async def test_one_form_by_its_name_or_id(form: str):
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM, WEDDING_FORM])
        serve_leads(facebook, "502", [lead(2, NOON - 60)])
        assert (await check(form=form))[0] == ["2"]


@pytest.mark.parametrize(
    "form, forms",
    [
        ("Funeral", [QUOTE_FORM]),
        ("free quote", [QUOTE_FORM, {**QUOTE_FORM, "id": "9"}]),
    ],
)
async def test_a_form_is_never_guessed(form: str, forms: list[Any]):
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, forms)
        with pytest.raises(BlockExecutionError, match="lead form"):
            await check(form=form)


def _forms(first: int, count: int, status: str) -> list[dict[str, str]]:
    return [
        {"id": str(n), "name": f"Form {n}", "status": status}
        for n in range(first, first + count)
    ]


async def test_a_form_that_was_just_archived_still_gives_its_leads():
    with fake_facebook() as facebook:
        facebook.serve_list(
            FORMS, _forms(501, 1, "ARCHIVED") + _forms(502, 1, "ACTIVE")
        )
        serve_leads(facebook, "501", [lead(1, NOON - 90)])
        serve_leads(facebook, "502", [lead(2, NOON - 60)])
        assert (await check())[0] == ["1", "2"]


async def test_archived_forms_do_not_crowd_out_the_ones_in_use():
    forms = _forms(1000, MAX_FORMS, "ARCHIVED") + _forms(2000, MAX_FORMS, "ACTIVE")
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, forms)
        for form in forms[MAX_FORMS:]:
            serve_leads(facebook, form["id"], [])
        serve_leads(facebook, "2099", [lead(1, NOON - 60)])
        assert (await check())[0] == ["1"]


async def test_more_forms_in_use_than_a_check_can_read_is_an_error():
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, _forms(2000, MAX_FORMS + 1, "ACTIVE"))
        with pytest.raises(BlockExecutionError, match="more than 100 lead forms"):
            await check()
        serve_leads(facebook, "2100", [lead(1, NOON - 60)])
        assert (await check(form="Form 2100"))[0] == ["1"]


async def test_a_checkpoint_of_another_form_is_refused():
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM, WEDDING_FORM])
        serve_leads(facebook, "501", [])
        _, checkpoint, _ = await check(form="501")
        with pytest.raises(BlockExecutionError, match="another list"):
            await check(checkpoint)


async def test_a_checkpoint_of_another_page_is_refused():
    with fake_facebook() as facebook:
        facebook.serve(PAGES, lambda request: {"data": [PAGE, CAFE]})
        facebook.serve_list(FORMS, [])
        facebook.serve_list("GET /102/leadgen_forms", [])
        _, checkpoint, _ = await check("", BOTH_PAGES, page="Maple Florist")
        with pytest.raises(BlockExecutionError, match="another list"):
            await check(checkpoint, BOTH_PAGES, page="Maple Cafe")


@pytest.mark.parametrize("checkpoint", ["yesterday", "{}", '{"about":"x","since":1}x'])
async def test_a_checkpoint_somebody_typed_is_refused(checkpoint: str):
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [])
        with pytest.raises(BlockExecutionError, match="checkpoint"):
            await check(checkpoint)


async def test_a_filter_facebook_ignores_does_not_bring_back_old_leads():
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM])
        facebook.serve_list(
            "GET /501/leads", [lead(2, NOON - 60), lead(1, NOON - 90 * 86400)]
        )
        assert (await check())[0] == ["2"]


async def test_too_many_leads_to_read_is_an_error_and_not_a_gap():
    rows = [lead(n, NOON - 60) for n in range(MAX_LIST_PAGES + 1)]
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM])
        facebook.serve_list("GET /501/leads", rows, size=1)
        with pytest.raises(BlockExecutionError, match="more than one check can read"):
            await check()


async def test_a_failure_on_a_later_page_returns_nothing():
    with fake_facebook() as facebook:
        facebook.serve_list(FORMS, [QUOTE_FORM])
        rows = [lead(n, NOON - 60) for n in range(200)]
        facebook.on("GET /501/leads", listing(rows, None, 100), refusal(80005))
        with pytest.raises(BlockExecutionError, match="limiting"):
            await check()
