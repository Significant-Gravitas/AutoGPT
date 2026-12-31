"""What the staff list of team plans leaves in an error report."""

import json
import sys

import pytest
from prisma.errors import RawQueryError
from sentry_sdk.consts import DEFAULT_OPTIONS
from sentry_sdk.utils import event_from_exception

from backend.data import org_plan_list
from backend.data.org_plan_list import OrgPlanSearch, OrgPlansUnreadableError
from backend.util.metrics import _before_send

SEARCHED = "maya@bakery.example"


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["counts", "page"])
async def test_the_error_says_which_query_failed_and_how(
    monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    async def fails(query: str, *args: object) -> list[object]:
        if ("COUNT(*)::int AS plans" in query) is (failing == "page"):
            return []
        raise RawQueryError(
            {
                "user_facing_error": {
                    "error_code": "P2010",
                    "meta": {"code": "42703", "message": f"no column for {args}"},
                }
            }
        )

    monkeypatch.setattr(org_plan_list, "query_raw_with_schema", fails)
    with pytest.raises(OrgPlansUnreadableError) as failed:
        await org_plan_list.list_org_plans(OrgPlanSearch(name_or_email=SEARCHED))

    assert str(failed.value) == (
        "The list of plans couldn't be read: the query of the "
        f"{failing} failed (RawQueryError, P2010, 42703)"
    )


@pytest.mark.asyncio
async def test_a_search_that_fails_isnt_reported_with_what_was_searched_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fails(query: str, *args: object) -> None:
        raise ConnectionError(f"no answer to {args}")

    monkeypatch.setattr(org_plan_list, "query_raw_with_schema", fails)
    try:
        await org_plan_list.list_org_plans(OrgPlanSearch(name_or_email=SEARCHED))
    except OrgPlansUnreadableError:
        event, hint = event_from_exception(
            sys.exc_info(), client_options=DEFAULT_OPTIONS
        )
    else:
        pytest.fail("the search answered")
    event["request"] = {"data": {"name_or_email": SEARCHED, "page": 1}}

    reported = json.dumps(_before_send(event, hint), default=str)

    assert "maya" not in reported and "bakery" not in reported
    # Still something to go by.
    assert "ConnectionError" in reported and "list_org_plans" in reported
