"""Creating draft shifts and publishing them."""

from asyncio import Event
from typing import Any
from unittest.mock import patch

import pytest

from backend.blocks.deputy import publish_shifts
from backend.blocks.deputy._api import CHECK_BEFORE_RETRY
from backend.blocks.deputy._fake_deputy_test import (
    AREAS,
    COMPANIES,
    CREATE,
    EMPLOYEES,
    HARBOUR,
    KITCHEN,
    LINDA,
    MAIN_STREET,
    PUBLISH,
    SHIFTS,
    fake_deputy,
    refusal,
    reply,
    run,
    shift,
)
from backend.blocks.deputy.create_shift import DeputyCreateShiftBlock
from backend.blocks.deputy.publish_shifts import (
    CHECK_AFTER_SECONDS,
    DeputyPublishShiftsBlock,
)
from backend.util.exceptions import BlockError

LOCATION_TIME = "GET /v1/time/1"
SAVED = {
    "id": 1170,
    "start": "2026-11-16T09:00:00-06:00",
    "end": "2026-11-16T17:00:00-06:00",
    "duration": 7.5,
    "cost": 220,
    "area": 11,
    "employee": 2,
    "note": None,
    "warning": "",
    "isPublished": False,
    "isOpen": False,
}
ACCEPTED = {"success": True, "metadata": {"operation": {"operationId": "op-1"}}}


@pytest.fixture
def deputy():
    with fake_deputy() as fake:
        fake.on(CREATE, {"success": True, "data": SAVED})
        fake.on(PUBLISH, ACCEPTED)
        yield fake


async def create(**inputs: Any) -> dict[str, Any]:
    return await run(
        DeputyCreateShiftBlock(),
        **{
            "area": "Kitchen",
            "location": "Main Street",
            "day": "2026-11-16",
            "start_time": "09:00",
            "end_time": "17:00",
            **inputs,
        },
    )


async def publish(*shift_ids: int, **inputs: Any) -> dict[str, Any]:
    return await run(DeputyPublishShiftsBlock(), shift_ids=list(shift_ids), **inputs)


def created(deputy) -> dict[str, Any]:
    (call,) = deputy.sent(CREATE)
    assert list(call["json"]) == ["shift"]
    return call["json"]["shift"]


async def test_a_shift_is_a_draft_at_the_locations_own_time(deputy):
    outputs = await create(employee="Linda Park")

    assert created(deputy) == {
        "start": "2026-11-16T09:00:00-06:00",
        "end": "2026-11-16T17:00:00-06:00",
        "area": 11,
        "employee": 2,
        "isOpen": False,
        "isPublished": False,
    }
    assert outputs["shift_id"] == 1170
    assert outputs["shift"] == {
        "id": 1170,
        "date": "2026-11-16",
        "start": "2026-11-16T09:00:00-06:00",
        "end": "2026-11-16T17:00:00-06:00",
        "hours": 7.5,
        "employee_id": 2,
        "employee": "Linda Park",
        "open": False,
        "published": False,
        "area_id": 11,
        "area": "Kitchen",
        "location_id": 1,
        "location": "Main Street",
        "note": "",
    }
    assert "warning" not in outputs


async def test_a_shift_for_nobody_is_open(deputy):
    await create()

    body = created(deputy)
    assert (body["employee"], body["isOpen"], body["isPublished"]) == (0, True, False)


async def test_a_note_and_a_meal_break_reach_deputy(deputy):
    await create(note=" Bring keys ", meal_break_minutes=30)

    body = created(deputy)
    assert body["note"] == "Bring keys"
    (meal,) = body["mealbreakSlots"]
    assert (meal["type"], meal["end"] - meal["start"]) == ("MEAL_BREAK", 1800)


async def test_a_night_shift_ends_the_next_day(deputy):
    await create(start_time="22:00", end_time="06:00")

    body = created(deputy)
    assert (body["start"], body["end"]) == (
        "2026-11-16T22:00:00-06:00",
        "2026-11-17T06:00:00-06:00",
    )


async def test_a_shift_across_a_clock_change_keeps_the_clock_times(deputy):
    # Chicago goes from UTC-5 to UTC-6 in the night of 1 November 2026.
    await create(day="2026-10-31", start_time="22:00", end_time="06:00")

    body = created(deputy)
    assert (body["start"], body["end"]) == (
        "2026-10-31T22:00:00-05:00",
        "2026-11-01T06:00:00-06:00",
    )


async def test_a_time_the_clocks_skip_is_refused(deputy):
    with pytest.raises(BlockError, match="no 02:30 on 2026-03-08"):
        await create(day="2026-03-08", start_time="02:30", end_time="10:00")

    assert deputy.sent(CREATE) == []


@pytest.mark.parametrize(
    "inputs, wording",
    [
        ({"end_time": "09:00"}, "same time"),
        ({"start_time": "09:00+02:00"}, "without a UTC offset"),
        ({"end_time": "09:30", "meal_break_minutes": 30}, "meal break"),
        ({"time_zone": "Chicago"}, "not a time zone"),
    ],
)
async def test_hours_that_make_no_sense_are_refused(deputy, inputs, wording):
    with pytest.raises(BlockError, match=wording):
        await create(**inputs)

    assert deputy.sent(CREATE) == []


@pytest.mark.parametrize(
    "answer",
    [{"time": 1}, {"timezone": None}, {"timezone": "Nowhere"}, refusal("No", 403)],
)
async def test_an_unknown_time_zone_is_asked_for_not_guessed(deputy, answer):
    deputy.on(LOCATION_TIME, answer)

    with pytest.raises(BlockError, match="Put it in time_zone"):
        await create()

    assert deputy.sent(CREATE) == []


@pytest.mark.parametrize(
    "answer, wording",
    [
        (refusal("Slow down", 429), "limiting requests"),
        (refusal("Signed out", 401), "Connect Deputy again"),
    ],
)
async def test_a_time_zone_that_could_not_be_looked_up_says_why(
    deputy, answer, wording
):
    """Filling in time_zone would not help with either."""
    deputy.on(LOCATION_TIME, answer)

    with pytest.raises(BlockError, match=wording):
        await create()

    assert deputy.sent(CREATE) == []


def test_the_time_zone_an_error_asks_for_is_not_hidden():
    fields = DeputyCreateShiftBlock().input_schema.jsonschema()["properties"]
    assert fields["time_zone"]["advanced"] is False


async def test_a_given_time_zone_is_used_without_asking_deputy(deputy):
    await create(time_zone="America/New_York")

    assert created(deputy)["start"] == "2026-11-16T09:00:00-05:00"
    assert deputy.sent(LOCATION_TIME) == []


async def test_an_area_name_in_two_locations_needs_the_location(deputy):
    with pytest.raises(BlockError, match=r"Kitchen at Harbour \(21\)"):
        await create(location="")

    assert deputy.sent(CREATE) == []


async def test_an_area_name_in_one_location_is_enough(deputy):
    await create(location="", area="counter")

    assert created(deputy)["area"] == 12


async def test_an_area_name_is_not_unclear_because_of_an_archived_location(deputy):
    deputy.on(COMPANIES, [{**HARBOUR, "Active": False}, MAIN_STREET])

    await create(location="")

    assert created(deputy)["area"] == 11


async def test_an_area_id_from_another_location_is_refused(deputy):
    with pytest.raises(BlockError, match="no area '21'"):
        await create(area="21")

    assert deputy.sent(CREATE) == []


@pytest.mark.parametrize(
    "route, records, inputs",
    [
        (AREAS, [{**KITCHEN, "Active": False}], {}),
        (COMPANIES, [HARBOUR, {**MAIN_STREET, "Active": False}], {}),
        (
            COMPANIES,
            [HARBOUR, {**MAIN_STREET, "Active": False}],
            {"location": "", "area": "Counter"},
        ),
        (EMPLOYEES, [{**LINDA, "Active": False}], {"employee": "Linda Park"}),
    ],
)
async def test_nothing_is_scheduled_for_an_archived_place_or_person(
    deputy, route, records, inputs
):
    deputy.on(route, records)

    with pytest.raises(BlockError, match="archived"):
        await create(**inputs)

    assert deputy.sent(CREATE) == []


async def test_deputys_warning_about_a_shift_is_passed_on(deputy):
    saved = {**SAVED, "warning": "Over 38 hours this week"}
    deputy.on(CREATE, {"success": True, "data": saved})

    assert (await create())["warning"] == "Over 38 hours this week"


@pytest.mark.parametrize(
    "answer, shown",
    [
        (refusal("Shift validation failed", 428), "Shift validation failed"),
        (
            refusal("Shift validation failed", 428, "on leave", "Overlap detected!"),
            "on leave; Overlap detected!",
        ),
    ],
)
async def test_deputys_reasons_for_refusing_a_shift_are_shown(deputy, answer, shown):
    deputy.on(CREATE, answer)

    with pytest.raises(BlockError, match=f"refused the request: {shown}"):
        await create(employee="Linda Park")


@pytest.mark.parametrize("answer", [TimeoutError(), reply({}, 503)])
async def test_a_shift_of_unknown_outcome_is_not_created_twice(deputy, answer):
    deputy.on(CREATE, answer)

    with pytest.raises(BlockError, match=CHECK_BEFORE_RETRY):
        await create()

    assert len(deputy.sent(CREATE)) == 1


async def test_only_the_drafts_named_are_published(deputy):
    later = {
        "Date": "2026-11-18T00:00:00-06:00",
        "StartTimeLocalized": "2026-11-18T09:00:00-06:00",
        "EndTimeLocalized": "2026-11-18T17:00:00-06:00",
    }
    drafts = [shift(1), shift(2, **later)]
    done = [{**each, "Published": True} for each in drafts]
    seen = shift(3, Published=True)
    deputy.on(SHIFTS, [*drafts, seen], done)

    outputs = await publish(1, 2, 3, 1)

    (call,) = deputy.sent(PUBLISH)
    assert call["json"] == {
        "shiftIds": [1, 2],
        "notificationMode": "PUBLISH_NOTIFICATION_EMAIL_PUSH",
        "isAllLocationsMode": False,
        "force": False,
        "start": "2026-11-16",
        "end": "2026-11-18",
    }
    assert deputy.sent(SHIFTS)[0]["json"]["search"]["s1"]["data"] == [1, 2, 3]
    assert outputs == {
        "published_ids": [1, 2],
        "unconfirmed_ids": [],
        "already_published_ids": [3],
    }


@pytest.mark.parametrize(
    "notify, mode",
    [
        ("sms", "PUBLISH_NOTIFICATION_SMS"),
        ("sms_email_and_push", "PUBLISH_NOTIFICATION_SMS_EMAIL_PUSH"),
        ("none", "PUBLISH_NOTIFICATION_NONE"),
    ],
)
async def test_staff_are_told_the_way_that_was_asked_for(deputy, notify, mode):
    deputy.on(SHIFTS, [shift(1)], [shift(1, Published=True)])

    await publish(1, notify=notify)

    assert deputy.sent(PUBLISH)[0]["json"]["notificationMode"] == mode


async def test_staff_are_not_told_twice_about_a_published_shift(deputy):
    deputy.on(SHIFTS, [shift(1, Published=True)])

    outputs = await publish(1)

    assert outputs["already_published_ids"] == [1]
    assert deputy.sent(PUBLISH) == []


async def test_one_missing_shift_stops_the_rest(deputy):
    deputy.on(SHIFTS, [shift(1)])

    with pytest.raises(BlockError, match="no shift 2 .* nothing was published"):
        await publish(1, 2)

    assert deputy.sent(PUBLISH) == []


async def test_a_shift_nobody_asked_for_is_never_published(deputy):
    deputy.on(SHIFTS, [shift(1), shift(8)], [shift(1, Published=True)])

    await publish(1)

    assert deputy.sent(PUBLISH)[0]["json"]["shiftIds"] == [1]


async def test_a_problem_deputy_finds_is_shown_with_the_persons_name(deputy):
    deputy.on(SHIFTS, [shift(1)])
    problem = {"reason": "Overlaps another shift", "employeeName": "Linda Park"}
    validation = {"errors": [problem], "isHardBlock": False}
    deputy.on(PUBLISH, {"success": False, "data": {"validation": validation}})

    with pytest.raises(BlockError, match="Linda Park: Overlaps another shift"):
        await publish(1)


async def test_publishing_is_checked_until_deputy_has_finished(deputy):
    draft = [shift(1)]
    deputy.on(SHIFTS, draft, draft, draft, [shift(1, Published=True)])

    outputs = await publish(1)

    assert outputs["published_ids"] == [1]
    assert deputy.sleep.await_count == 3


async def test_a_shift_deputy_is_slow_with_is_not_called_published(deputy):
    deputy.on(SHIFTS, [shift(1), shift(2)], [shift(1, Published=True), shift(2)])

    outputs = await publish(1, 2)

    assert (outputs["published_ids"], outputs["unconfirmed_ids"]) == ([1], [2])
    assert deputy.sleep.await_count == len(CHECK_AFTER_SECONDS)


async def test_a_failed_check_does_not_make_publishing_look_failed(deputy):
    deputy.on(SHIFTS, [shift(1)], refusal("Forbidden", 403))

    outputs = await publish(1)

    assert (outputs["published_ids"], outputs["unconfirmed_ids"]) == ([], [1])


async def test_checks_that_never_finish_do_not_hold_up_the_answer(deputy):
    async def never(seconds: float) -> None:
        await Event().wait()

    deputy.on(SHIFTS, [shift(1)])
    deputy.sleep.side_effect = never

    with patch.object(publish_shifts, "CHECK_FOR_SECONDS", 0):
        outputs = await publish(1)

    assert (outputs["published_ids"], outputs["unconfirmed_ids"]) == ([], [1])
    assert len(deputy.sent(PUBLISH)) == 1


async def test_a_publish_of_unknown_outcome_is_not_sent_again(deputy):
    deputy.on(SHIFTS, [shift(1)])
    deputy.on(PUBLISH, TimeoutError())

    with pytest.raises(BlockError, match=CHECK_BEFORE_RETRY):
        await publish(1)

    assert len(deputy.sent(PUBLISH)) == 1
