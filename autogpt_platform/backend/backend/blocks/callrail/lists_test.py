"""The call summary, and the lists of forms, companies and trackers."""

import pytest

from backend.blocks.callrail._fake_callrail_test import (
    ACCOUNT,
    fake_callrail,
    reply,
    run,
)
from backend.blocks.callrail.call_summary import CallRailCallSummaryBlock
from backend.blocks.callrail.companies import (
    CallRailFindCompaniesBlock,
    CallRailFindTrackersBlock,
)
from backend.blocks.callrail.forms import CallRailFindFormSubmissionsBlock
from backend.util.exceptions import BlockUnknownError

SUMMARY = f"GET {ACCOUNT}/calls/summary.json"
FORMS = f"GET {ACCOUNT}/form_submissions.json"
COMPANIES = f"GET {ACCOUNT}/companies.json"
TRACKERS = f"GET {ACCOUNT}/trackers.json"


def summary(total: int, *groups: dict) -> dict:
    return {
        "start_date": "2026-11-01T00:00:00-0500",
        "end_date": "2026-11-30T23:59:59-0600",
        "time_zone": "America/Chicago",
        "total_results": {"total_calls": total, "average_duration": 151},
        "grouped_by": "source",
        "grouped_results": list(groups),
    }


def page(name: str, *records: dict, number: int = 1, of: int = 1) -> dict:
    return {"page": number, "total_pages": of, "total_records": 7, name: list(records)}


async def test_a_summary_ranks_groups_and_says_which_days_it_counted():
    bing = {"key": "Bing", "total_calls": 30, "missed_calls": 4, "leads": 6}
    google = {"key": "Google Ads", "total_calls": 130, "missed_calls": 20}
    with fake_callrail() as callrail:
        callrail.on(SUMMARY, summary(160, bing, google))
        got = await run(CallRailCallSummaryBlock())
    assert [group["name"] for group in got["groups"]] == ["Google Ads", "Bing"]
    assert got["groups"][1]["missed_calls"] == 4
    assert got["totals"]["average_duration_seconds"] == 151
    assert got["ungrouped_calls"] == 0
    assert (got["first_day"], got["last_day"]) == ("2026-11-01", "2026-11-30")
    assert got["time_zone"] == "America/Chicago"


async def test_calls_missing_from_the_groups_are_counted():
    with fake_callrail() as callrail:
        callrail.on(SUMMARY, summary(160, {"key": "Bing", "total_calls": 30}))
        got = await run(CallRailCallSummaryBlock(), group_by="campaign")
    assert got["ungrouped_calls"] == 130


async def test_a_group_without_a_name_and_counts_without_a_number_are_kept():
    body = b"""{"start_date": "2026-11-01", "end_date": "2026-11-01",
        "time_zone": "UTC", "total_results": {"total_calls": 2, "leads": null},
        "grouped_results": [{"key": null, "total_calls": 2, "leads": null}]}"""
    with fake_callrail() as callrail:
        callrail.on(SUMMARY, reply(body))
        got = await run(CallRailCallSummaryBlock())
    assert (got["groups"][0]["name"], got["groups"][0]["leads"]) == ("", None)


async def test_a_summary_without_a_total_is_not_shown_as_zero():
    with fake_callrail() as callrail:
        callrail.on(SUMMARY, {**summary(0), "total_results": {}})
        with pytest.raises(BlockUnknownError, match="could not be read"):
            await run(CallRailCallSummaryBlock())


async def test_a_summary_sends_its_filters():
    with fake_callrail() as callrail:
        callrail.on(SUMMARY, summary(0))
        await run(
            CallRailCallSummaryBlock(),
            period="last_month",
            group_by="campaign",
            direction="inbound",
            min_duration_seconds=60,
            company_id="COM1",
            tracker_id="TRK1",
        )
        sent = callrail.params(SUMMARY)
    fields = sent.pop("fields").split(",")
    assert {"total_calls", "answered_calls", "missed_calls", "leads"} <= {*fields}
    assert sent == {
        "date_range": "last_month",
        "company_id": "COM1",
        "min_duration": "60",
        "group_by": "campaign",
        "direction": "inbound",
        "tracker_ids[]": "TRK1",
    }


async def test_a_summary_of_every_direction_says_so():
    with fake_callrail() as callrail:
        callrail.on(SUMMARY, summary(0))
        await run(CallRailCallSummaryBlock())
        assert callrail.params(SUMMARY)["direction"] == "all"


async def test_forms_are_shown_with_answers_and_the_next_page():
    form = {
        "id": "FOR1",
        "form_data": {"name": "Sam", "rooms": 3, "email": None},
        "source": "Google Ads",
        "submitted_at": "2026-11-02T17:46:28.000Z",
        "value": "$90",
        "tags": ["Quote"],
    }
    with fake_callrail() as callrail:
        callrail.on(FORMS, page("form_submissions", form, number=2, of=3))
        got = await run(CallRailFindFormSubmissionsBlock(), page=2)
    assert got["forms"][0]["answers"] == {"name": "Sam", "rooms": 3, "email": None}
    assert (got["forms"][0]["value"], got["forms"][0]["tags"]) == ("90.00", ["Quote"])
    assert (got["total"], got["has_more"], got["next_page"]) == (7, True, 3)


async def test_forms_send_their_filters():
    with fake_callrail() as callrail:
        callrail.on(FORMS, page("form_submissions"))
        await run(
            CallRailFindFormSubmissionsBlock(),
            period="yesterday",
            company_id="COM1",
            lead_status="good_lead",
            tags=["Quote"],
            page_size=25,
        )
        sent = callrail.params(FORMS)
    assert "lead_status" in sent.pop("fields").split(",")
    assert sent == {
        "date_range": "yesterday",
        "company_id": "COM1",
        "lead_status": "good_lead",
        "tags[]": "Quote",
        "sort": "submitted_at",
        "order": "desc",
        "page": "1",
        "per_page": "25",
    }


async def test_a_form_with_no_answers_or_score_is_still_listed():
    body = b"""{"page": 1, "total_pages": 1, "total_records": 1, "form_submissions":
        [{"id": "FOR1", "form_data": null, "lead_status": null, "value": null}]}"""
    with fake_callrail() as callrail:
        callrail.on(FORMS, reply(body))
        got = await run(CallRailFindFormSubmissionsBlock())
    assert got["forms"][0]["answers"] == {} and "next_page" not in got


async def test_companies_say_whether_transcripts_are_available():
    company = {"id": "COM1", "name": "Patel Plumbing", "premium_ci_enabled": True}
    with fake_callrail() as callrail:
        callrail.on(COMPANIES, page("companies", company))
        got = await run(CallRailFindCompaniesBlock(), name="Patel")
        sent = callrail.params(COMPANIES)
    assert got["companies"][0]["has_premium_conversation_intelligence"] is True
    assert (sent["search"], sent["status"]) == ("Patel", "active")


async def test_trackers_name_the_company_they_belong_to():
    tracker = {
        "id": "TRK1",
        "name": "Billboard",
        "tracking_numbers": ["+13035550191"],
        "company": {"id": "COM1", "name": "Patel Plumbing"},
        "campaign_name": None,
    }
    with fake_callrail() as callrail:
        callrail.on(TRACKERS, page("trackers", tracker))
        got = await run(
            CallRailFindTrackersBlock(), company_id="COM1", status="any", page_size=9
        )
        sent = callrail.params(TRACKERS)
    [found] = got["trackers"]
    assert (found["company_id"], found["company_name"]) == ("COM1", "Patel Plumbing")
    assert sent == {
        "company_id": "COM1",
        "fields": "campaign_name",
        "sort": "name",
        "order": "asc",
        "page": "1",
        "per_page": "9",
    }
