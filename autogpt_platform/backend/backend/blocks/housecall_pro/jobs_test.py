from typing import Any

import pytest

from backend.blocks.housecall_pro._fake_housecall_test import (
    ADD_JOB,
    ADD_VISIT,
    COMPANY,
    JOB,
    JOBS,
    MOVE_VISIT,
    UNSCHEDULED,
    VISITS,
    appointment,
    fake_housecall_pro,
    job,
    listing,
    reply,
    run,
)
from backend.blocks.housecall_pro.jobs import (
    HousecallProCreateJobBlock,
    HousecallProListJobsBlock,
    HousecallProRescheduleJobBlock,
)
from backend.util.exceptions import BlockExecutionError

LIST = HousecallProListJobsBlock()
CREATE = HousecallProCreateJobBlock()
RESCHEDULE = HousecallProRescheduleJobBlock()
FOR_SAM = {"customer_id": "cus_1", "address_id": "adr_1"}
MORNING = {"start": "2026-03-23T09:00", "end": "2026-03-23T11:00"}


async def test_a_job_shows_its_own_clock_and_exact_amounts():
    with fake_housecall_pro() as fake:
        fake.on(JOBS, listing("jobs", job()))
        found = await run(LIST)
    assert found["jobs"] == [
        {
            "id": "job_1",
            "number": "1042",
            "description": "Water heater repair",
            "status": "scheduled",
            "customer_id": "cus_1",
            "customer": "Sam Patel",
            "address_id": "adr_1",
            "address": "123 Main Street, Tulsa, OK 74103",
            "schedule": {
                "start": "2026-03-23T09:00:00-05:00",
                "end": "2026-03-23T11:00:00-05:00",
                "time_zone": "America/Chicago",
                "arrival_window_minutes": 60,
            },
            "crew": ["Linda Park"],
            "total": "180.05",
            "owed": "80.05",
        }
    ]
    assert fake.sent(COMPANY) == []


async def test_a_period_covers_whole_days_on_the_companys_calendar():
    """The clocks go forward on 8 March, so the period's two ends have
    different offsets from UTC."""
    with fake_housecall_pro() as fake:
        fake.on(JOBS, listing("jobs"))
        await run(
            LIST,
            start_date="2026-03-07",
            end_date="2026-03-08",
            customer_id=" cus_1 ",
            status=["scheduled", "in_progress"],
        )
    assert fake.params(JOBS) == {
        "page": "1",
        "page_size": "50",
        "sort_by": "created_at",
        "sort_direction": "desc",
        "customer_id": "cus_1",
        "work_status[]": ["scheduled", "in_progress"],
        "scheduled_start_min": "2026-03-07T06:00:00Z",
        "scheduled_start_max": "2026-03-09T04:59:59Z",
    }


@pytest.mark.parametrize("zone", ["", None, "Central Time", "../etc"])
async def test_days_need_a_time_zone_to_mean_anything(zone: str | None):
    with fake_housecall_pro() as fake:
        fake.on(COMPANY, {"time_zone": zone})
        with pytest.raises(BlockExecutionError, match="which time zone"):
            await run(LIST, start_date="2026-03-07")
    assert fake.sent(JOBS) == []


@pytest.mark.parametrize(
    "start, end, problem",
    [
        ("2026-03-08", "2026-03-07", "before the start"),
        ("2026-03-08", "9999-12-31", "Check the year"),
        ("0001-01-01", None, "Check the year"),
    ],
)
async def test_a_period_that_cannot_be_is_refused(
    start: str, end: str | None, problem: str
):
    with fake_housecall_pro() as fake:
        with pytest.raises(BlockExecutionError, match=problem):
            await run(LIST, start_date=start, end_date=end)
    assert fake.calls == []


async def test_a_job_with_nothing_filled_in_is_still_listed():
    empty = {key: None for key in job()} | {"id": "job_1"}
    with fake_housecall_pro() as fake:
        fake.on(JOBS, listing("jobs", empty, job(schedule=UNSCHEDULED)))
        found = await run(LIST)
    bare, unscheduled = found["jobs"]
    assert (bare["total"], bare["owed"], bare["crew"]) == (None, None, [])
    assert unscheduled["schedule"]["start"] == ""


async def test_a_time_without_a_known_zone_is_marked_as_utc():
    schedule = {**UNSCHEDULED, "scheduled_start": "2026-03-23T14:00:00"}
    with fake_housecall_pro() as fake:
        fake.on(JOBS, listing("jobs", job(schedule=schedule)))
        found = await run(LIST)
    assert found["jobs"][0]["schedule"]["start"] == "2026-03-23T14:00:00+00:00"


async def test_a_job_list_that_is_cut_short_says_so():
    with fake_housecall_pro() as fake:
        fake.on(JOBS, listing("jobs", job(), pages=2, total=51))
        found = await run(LIST)
    assert (found["total_count"], found["has_more"], found["next_page"]) == (
        51,
        True,
        2,
    )


async def test_a_scheduled_job_is_sent_in_utc_with_prices_in_cents():
    with fake_housecall_pro() as fake:
        fake.on(ADD_JOB, reply(job(), 201))
        made = await run(
            CREATE,
            **FOR_SAM,
            **MORNING,
            arrival_window_minutes=60,
            line_items=[
                {"name": "Water heater repair", "unit_price": "129.99"},
                {"name": "Pipe", "description": "Copper", "quantity": "2.5"},
            ],
            notes=" Gate code 1234 ",
        )
    assert fake.body(ADD_JOB) == {
        "customer_id": "cus_1",
        "address_id": "adr_1",
        "schedule": {
            "scheduled_start": "2026-03-23T14:00:00Z",
            "scheduled_end": "2026-03-23T16:00:00Z",
            "arrival_window": 60,
        },
        "line_items": [
            {"name": "Water heater repair", "quantity": 1, "unit_price": 12999},
            {
                "name": "Pipe",
                "description": "Copper",
                "quantity": 2.5,
                "unit_price": 0,
            },
        ],
        "notes": "Gate code 1234",
    }
    assert (made["job_id"], made["job_number"]) == ("job_1", "1042")
    assert made["job"]["schedule"]["start"] == "2026-03-23T09:00:00-05:00"


async def test_a_job_without_a_time_is_left_unscheduled():
    with fake_housecall_pro() as fake:
        fake.on(ADD_JOB, reply(job(schedule=None), 201))
        await run(CREATE, **FOR_SAM)
    assert fake.body(ADD_JOB) == FOR_SAM


async def test_a_time_with_its_own_offset_is_kept():
    with fake_housecall_pro() as fake:
        fake.on(ADD_JOB, reply(job(), 201))
        await run(
            CREATE,
            **FOR_SAM,
            start="2026-03-23T09:00:00-07:00",
            end="2026-03-23T18:00:00Z",
        )
    assert fake.body(ADD_JOB)["schedule"] == {
        "scheduled_start": "2026-03-23T16:00:00Z",
        "scheduled_end": "2026-03-23T18:00:00Z",
    }


@pytest.mark.parametrize(
    "inputs, problem",
    [
        ({"start": "2026-03-23T09:00"}, "both a start and an end"),
        ({"end": "2026-03-23T09:00"}, "both a start and an end"),
        ({"arrival_window_minutes": 30}, "arrival window needs"),
        ({"line_items": [{"name": "Repair", "unit_price": "NaN"}]}, "unit_price"),
        ({"line_items": [{"name": "Repair", "unit_price": "1.005"}]}, "unit_price"),
        ({"line_items": [{"name": "Repair", "unit_price": "-5"}]}, "unit_price"),
        ({"line_items": [{"name": "Repair", "quantity": "Infinity"}]}, "quantity"),
        ({"customer_id": " "}, "Must not be blank"),
    ],
)
async def test_a_job_that_makes_no_sense_is_refused(
    inputs: dict[str, Any], problem: str
):
    with fake_housecall_pro() as fake:
        with pytest.raises(BlockExecutionError, match=problem):
            await run(CREATE, **{**FOR_SAM, **inputs})
    assert fake.calls == []


@pytest.mark.parametrize(
    "start, end, problem",
    [
        ("2026-03-23T11:00", "2026-03-23T11:00", "after the start"),
        ("2026-03-23T11:00", "2026-03-23T09:00", "after the start"),
        ("2026-03-08T02:30", "2026-03-08T05:00", "no 02:30"),
        ("0001-01-01T00:00", "2026-03-08T05:00", "Check the year"),
    ],
)
async def test_a_time_that_cannot_be_is_refused(start: str, end: str, problem: str):
    with fake_housecall_pro() as fake:
        with pytest.raises(BlockExecutionError, match=problem):
            await run(CREATE, **FOR_SAM, start=start, end=end)
    assert fake.changes() == []


async def test_moving_a_job_keeps_its_length_window_and_crew():
    """The new day is after the clocks change, so the same length is not the
    same clock distance from UTC."""
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": [appointment()]})
        fake.on(MOVE_VISIT, appointment())
        moved = await run(RESCHEDULE, job_id=" job_1 ", start="2026-11-02T13:00")
    assert fake.body(MOVE_VISIT) == {
        "start_time": "2026-11-02T19:00:00Z",
        "end_time": "2026-11-02T21:00:00Z",
        "arrival_window_minutes": 60,
        "dispatched_employees_ids": ["pro_1", "pro_2"],
    }
    assert moved == {
        "job_id": "job_1",
        "start": "2026-11-02T13:00:00-06:00",
        "end": "2026-11-02T15:00:00-06:00",
        "previous_start": "2026-03-23T09:00:00-05:00",
        "changed": True,
    }


async def test_a_move_is_on_the_companys_clock_even_for_a_job_in_another_zone():
    """As when the job was created. The reply shows the clock at the job."""
    denver = {**job()["schedule"], "time_zone": "America/Denver"}
    with fake_housecall_pro() as fake:
        fake.on(JOB, job(schedule=denver))
        fake.on(VISITS, {"appointments": [appointment()]})
        fake.on(MOVE_VISIT, appointment())
        moved = await run(RESCHEDULE, job_id="job_1", start="2026-03-24T09:00")
    assert fake.body(MOVE_VISIT)["start_time"] == "2026-03-24T14:00:00Z"
    assert moved["start"] == "2026-03-24T08:00:00-06:00"
    assert moved["previous_start"] == "2026-03-23T08:00:00-06:00"


async def test_a_new_end_and_arrival_window_are_sent():
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": [appointment()]})
        fake.on(MOVE_VISIT, appointment())
        await run(
            RESCHEDULE,
            job_id="job_1",
            start="2026-03-23T09:00",
            end="2026-03-23T10:00",
            arrival_window_minutes=0,
        )
    body = fake.body(MOVE_VISIT)
    assert body["end_time"] == "2026-03-23T15:00:00Z"
    assert body["arrival_window_minutes"] == 0


async def test_a_job_already_at_that_time_is_left_alone():
    """Saving it again could message the customer for nothing."""
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": [appointment()]})
        same = await run(RESCHEDULE, job_id="job_1", start="2026-03-23T09:00")
    assert same["changed"] is False
    assert fake.changes() == []


async def test_an_unscheduled_job_gets_its_first_visit():
    with fake_housecall_pro() as fake:
        fake.on(JOB, job(work_status="needs scheduling", schedule=UNSCHEDULED))
        fake.on(VISITS, {"appointments": []})
        fake.on(ADD_VISIT, reply(appointment(), 201))
        with pytest.raises(BlockExecutionError, match="Give an end"):
            await run(RESCHEDULE, job_id="job_1", start="2026-03-23T09:00")
        done = await run(RESCHEDULE, job_id="job_1", **MORNING)
    assert fake.body(ADD_VISIT) == {
        "start_time": "2026-03-23T14:00:00Z",
        "end_time": "2026-03-23T16:00:00Z",
        "dispatched_employees_ids": ["pro_1"],
    }
    assert "previous_start" not in done


@pytest.mark.parametrize("offset", ["-05:00", "-06:00"])
async def test_a_job_in_the_repeated_hour_is_left_alone_too(offset: str):
    start, end = f"2026-11-01T01:15:00{offset}", f"2026-11-01T01:45:00{offset}"
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        visit = appointment(start_time=start, end_time=end)
        fake.on(VISITS, {"appointments": [visit]})
        same = await run(RESCHEDULE, job_id="job_1", start=start, end=end)
    assert same["changed"] is False
    assert fake.changes() == []


async def test_a_job_shorter_than_a_second_is_refused():
    """Only whole seconds are sent, so it would start and end at once."""
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": [appointment()]})
        with pytest.raises(BlockExecutionError, match="after the start"):
            await run(
                RESCHEDULE,
                job_id="job_1",
                start="2026-03-24T09:00:00.100",
                end="2026-03-24T09:00:00.900",
            )
    assert fake.changes() == []


async def test_an_anytime_visit_needs_an_end():
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": [appointment(anytime=True)]})
        fake.on(MOVE_VISIT, appointment())
        with pytest.raises(BlockExecutionError, match="Give an end"):
            await run(RESCHEDULE, job_id="job_1", start="2026-03-23T09:00")
        done = await run(RESCHEDULE, job_id="job_1", **MORNING)
    assert done["changed"] is True


@pytest.mark.parametrize(
    "status",
    ["in progress", "complete rated", "complete unrated", "pro canceled", None],
)
async def test_a_job_that_is_under_way_or_over_is_left_alone(status: str | None):
    with fake_housecall_pro() as fake:
        fake.on(JOB, job(work_status=status))
        with pytest.raises(BlockExecutionError, match="left alone"):
            await run(RESCHEDULE, job_id="job_1", start="2026-03-24T09:00")
    assert fake.changes() == []


async def test_a_job_status_in_an_error_is_one_short_line():
    with fake_housecall_pro() as fake:
        fake.on(JOB, job(work_status="on\nhold " + "x" * 500))
        with pytest.raises(BlockExecutionError, match="This job is on hold") as error:
            await run(RESCHEDULE, job_id="job_1", start="2026-03-24T09:00")
    assert len(str(error.value)) < 400


@pytest.mark.parametrize(
    "visits, problem",
    [
        ([appointment(), appointment("appt_2")], "has 2 visits"),
        ([], "does not show the visit"),
        ([appointment(dispatched_employees_ids=None)], "who is assigned"),
    ],
    ids=["several", "hidden", "crew unknown"],
)
async def test_a_job_that_cannot_be_moved_safely_is_left_alone(
    visits: list[dict[str, Any]], problem: str
):
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": visits})
        with pytest.raises(BlockExecutionError, match=problem):
            await run(RESCHEDULE, job_id="job_1", start="2026-03-24T09:00")
    assert fake.changes() == []


async def test_an_unknown_job_says_how_to_find_the_right_one():
    with fake_housecall_pro() as fake:
        fake.on(JOB, reply({}, 404))
        with pytest.raises(BlockExecutionError, match="no record with that ID"):
            await run(RESCHEDULE, job_id="job_1", start="2026-03-24T09:00")


async def test_a_visit_moved_while_the_job_was_being_read_is_still_moved():
    """The job still shows 9:00, but by now its visit is at 10:00."""
    later = {"start_time": "2026-03-23T15:00:00Z", "end_time": "2026-03-23T18:00:00Z"}
    with fake_housecall_pro() as fake:
        fake.on(JOB, job())
        fake.on(VISITS, {"appointments": [appointment(**later)]})
        fake.on(MOVE_VISIT, appointment())
        moved = await run(RESCHEDULE, job_id="job_1", start="2026-03-23T09:00")
    assert moved["changed"] is True
    assert moved["previous_start"] == "2026-03-23T10:00:00-05:00"
    assert fake.body(MOVE_VISIT)["end_time"] == "2026-03-23T17:00:00Z"


async def test_a_job_zone_nobody_knows_does_not_stop_a_move():
    odd = {**job()["schedule"], "time_zone": "Mars/Olympus"}
    with fake_housecall_pro() as fake:
        fake.on(JOB, job(schedule=odd))
        fake.on(VISITS, {"appointments": [appointment()]})
        fake.on(MOVE_VISIT, appointment())
        moved = await run(RESCHEDULE, job_id="job_1", start="2026-03-24T09:00")
    assert moved["start"] == "2026-03-24T09:00:00-05:00"
