"""List, create and reschedule Housecall Pro jobs."""

from contextlib import suppress
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import HousecallProAPI, HousecallProError, one_line, path_id
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    HousecallProCredentials,
    HousecallProCredentialsInput,
    housecall_pro_credentials_field,
)
from ._dates import check_order, company_zone, on_clock, parse_zone, utc_text
from ._money import Price, to_cents
from ._paging import (
    Listing,
    ListOutput,
    Page,
    ScheduledListInput,
    page_of,
    paging_outputs,
)
from ._records import (
    HousecallProJob,
    JobRecord,
    Moment,
    RecordId,
    Visit,
    assume_utc,
    iso,
    not_blank,
)

JOBS_URL = "/jobs"
MAX_ARRIVAL_WINDOW_MINUTES = 24 * 60

_TEST_JOB = HousecallProJob(
    id="job_1",
    number="1042",
    description="Water heater repair",
    status="scheduled",
    customer_id="cus_1",
    customer="Sam Patel",
    address_id="adr_1",
    address="123 Main St, Tulsa, OK 74103",
    schedule=Visit(
        start="2026-03-23T09:00:00-05:00",
        end="2026-03-23T11:00:00-05:00",
        time_zone="America/Chicago",
        arrival_window_minutes=60,
    ),
    crew=["Linda Park"],
    total="180.00",
    owed="180.00",
)


class _Jobs(Listing):
    jobs: list[JobRecord]


class HousecallProListJobsBlock(Block):
    """List jobs for a period or a customer."""

    person_use = PersonUse.CANT_TELL

    class Input(ScheduledListInput):
        pass

    class Output(ListOutput):
        jobs: list[HousecallProJob] = SchemaField(
            description="Jobs with status, schedule, address, crew and amounts"
        )

    def __init__(self):
        super().__init__(
            id="a06b3741-6462-45c7-ae6b-8c596167941b",
            description=(
                "List Housecall Pro jobs for a period, a customer or a status, "
                "with schedule, address, crew, total and what is still owed. "
                "They come most recently created first, not in order of "
                "schedule. A period covers jobs that start in it, so it leaves "
                "out unscheduled jobs and ones already under way before it."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProListJobsBlock.Input,
            output_schema=HousecallProListJobsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-03-23",
                "end_date": "2026-03-27",
            },
            test_output=[
                ("jobs", [_TEST_JOB]),
                ("total_count", 1),
                ("has_more", False),
            ],
            test_mock={"list_jobs": lambda *args: Page(rows=[_TEST_JOB], total=1)},
            effect=BlockEffect.READ,
            display_name="List Housecall Pro Jobs",
        )

    @staticmethod
    async def list_jobs(
        credentials: HousecallProCredentials, input_data: Input
    ) -> Page[HousecallProJob]:
        api = HousecallProAPI(credentials)
        found = await api.get(_Jobs, JOBS_URL, await input_data.filters(api))
        return page_of([job.job() for job in found.jobs], found, input_data.page)

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_jobs(credentials, input_data)
        yield "jobs", found.rows
        async for output in paging_outputs(found):
            yield output


class JobLineItem(BaseModel):
    name: str = Field(min_length=1, description="The service or part")
    description: str = ""
    quantity: Annotated[Decimal, Field(gt=0, max_digits=9, decimal_places=2)] = Decimal(
        1
    )
    unit_price: Price = Field(
        default=Decimal(0), description='Price of one, such as "125.00"'
    )

    def body(self) -> dict[str, str | int | float]:
        whole = self.quantity == self.quantity.to_integral_value()
        item: dict[str, str | int | float] = {
            "name": self.name,
            "quantity": int(self.quantity) if whole else float(self.quantity),
            "unit_price": to_cents(self.unit_price),
        }
        if self.description:
            item["description"] = self.description
        return item


class HousecallProCreateJobBlock(Block):
    """Create a job, on the schedule or waiting for a time."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: HousecallProCredentialsInput = housecall_pro_credentials_field()
        customer_id: str = SchemaField(
            description=(
                "Customer ID from Find Housecall Pro Customers or Create "
                "Housecall Pro Customer"
            ),
            min_length=1,
        )
        address_id: str = SchemaField(
            description="ID of the customer's service address, from the same block",
            min_length=1,
        )
        start: datetime | None = SchemaField(
            default=None,
            description=(
                "Start, as the clock reads at the company, such as "
                "2026-03-23T09:00. For a customer in another time zone, add "
                "theirs, such as 2026-03-23T09:00-07:00. Left out, the job "
                "waits to be scheduled"
            ),
            advanced=False,
        )
        end: datetime | None = SchemaField(
            default=None,
            description="End. Needed when there is a start",
            advanced=False,
        )
        arrival_window_minutes: int | None = SchemaField(
            default=None,
            ge=0,
            le=MAX_ARRIVAL_WINDOW_MINUTES,
            description="How long after the start the crew may arrive, in minutes",
        )
        line_items: list[JobLineItem] = SchemaField(
            default_factory=list,
            description="What the job is for, with quantities and prices",
            advanced=False,
        )
        notes: str = SchemaField(
            default="", description="Notes to put on the job", advanced=False
        )

        _ids_not_blank = field_validator("customer_id", "address_id")(not_blank)

        @model_validator(mode="after")
        def _whole_schedule(self):
            if (self.start is None) != (self.end is None):
                raise ValueError("Give both a start and an end, or neither.")
            if self.start is None and self.arrival_window_minutes is not None:
                raise ValueError("An arrival window needs a start and an end.")
            return self

    class Output(BlockSchemaOutput):
        job: HousecallProJob = SchemaField(description="The job as it was saved")
        job_id: str = SchemaField(description="ID of the new job")
        job_number: str = SchemaField(description="The job's number in Housecall Pro")

    def __init__(self):
        super().__init__(
            id="1902df87-07bf-4a4a-b85e-0fdfc3f874de",
            description=(
                "Create a job in Housecall Pro for a customer and address that "
                "are already there. With a start and end it goes on the "
                "schedule, and Housecall Pro may text and email the customer "
                "that it is booked; that depends on the notification settings "
                "in Housecall Pro and can't be turned off here. Without them it "
                "waits unscheduled. Housecall Pro may assign an employee itself; "
                "the job's crew shows who. Every run adds another job."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProCreateJobBlock.Input,
            output_schema=HousecallProCreateJobBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "customer_id": "cus_1",
                "address_id": "adr_1",
                "start": "2026-03-23T09:00",
                "end": "2026-03-23T11:00",
                "line_items": [{"name": "Water heater repair", "unit_price": "180"}],
            },
            test_output=[
                ("job", _TEST_JOB),
                ("job_id", _TEST_JOB.id),
                ("job_number", _TEST_JOB.number),
            ],
            test_mock={"create_job": lambda *args: _TEST_JOB},
            effect=BlockEffect.EXTERNAL,
            display_name="Create Housecall Pro Job",
        )

    @staticmethod
    async def create_job(
        credentials: HousecallProCredentials, input_data: Input
    ) -> HousecallProJob:
        api = HousecallProAPI(credentials)
        body: dict[str, Any] = {
            "customer_id": input_data.customer_id.strip(),
            "address_id": input_data.address_id.strip(),
        }
        if input_data.start and input_data.end:
            zone = await company_zone(api)
            start = on_clock(input_data.start, zone)
            end = on_clock(input_data.end, zone)
            check_order(start, end)
            schedule: dict[str, str | int] = {
                "scheduled_start": utc_text(start),
                "scheduled_end": utc_text(end),
            }
            if input_data.arrival_window_minutes is not None:
                schedule["arrival_window"] = input_data.arrival_window_minutes
            body["schedule"] = schedule
        if input_data.line_items:
            body["line_items"] = [item.body() for item in input_data.line_items]
        if notes := input_data.notes.strip():
            body["notes"] = notes
        return (await api.write(JobRecord, "POST", JOBS_URL, body)).job()

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        job = await self.create_job(credentials, input_data)
        yield "job", job
        yield "job_id", job.id
        yield "job_number", job.number


class Rescheduled(BaseModel):
    start: str
    end: str
    previous_start: str = ""
    changed: bool = True


class HousecallProRescheduleJobBlock(Block):
    """Move a job to a new time, or give an unscheduled one its first."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: HousecallProCredentialsInput = housecall_pro_credentials_field()
        job_id: str = SchemaField(
            description="Job ID from List Housecall Pro Jobs", min_length=1
        )
        start: datetime = SchemaField(
            description=(
                "New start, as the clock reads at the company, such as "
                "2026-03-23T09:00. For a customer in another time zone, add "
                "theirs, such as 2026-03-23T09:00-07:00"
            )
        )
        end: datetime | None = SchemaField(
            default=None,
            description=(
                "New end. Left out, the job stays as long as it was; a job with "
                "no time yet needs one"
            ),
            advanced=False,
        )
        arrival_window_minutes: int | None = SchemaField(
            default=None,
            ge=0,
            le=MAX_ARRIVAL_WINDOW_MINUTES,
            description="New arrival window. Left out, it stays as it was",
        )

        _job_id_not_blank = field_validator("job_id")(not_blank)

    class Output(BlockSchemaOutput):
        job_id: str = SchemaField(description="ID of the job")
        start: str = SchemaField(description="The job's start now")
        end: str = SchemaField(description="The job's end now")
        previous_start: str = SchemaField(
            description="The start it had before; left out when it had none"
        )
        changed: bool = SchemaField(
            description="False when the job was already at this time"
        )

    def __init__(self):
        super().__init__(
            id="0a48f15b-cb97-4c90-88a3-99dc60b3acec",
            description=(
                "Move a Housecall Pro job to a new time, or put an unscheduled "
                "one on the schedule. The assigned employees stay the same. "
                "Housecall Pro may text and email the customer and alert the "
                "assigned employees, or send nothing; that can't be set here, so "
                "don't count on it to tell the customer. It refuses jobs "
                "with several visits, and ones already started, finished or "
                "canceled."
            ),
            categories={BlockCategory.CRM},
            input_schema=HousecallProRescheduleJobBlock.Input,
            output_schema=HousecallProRescheduleJobBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "job_id": "job_1",
                "start": "2026-03-24T13:00",
            },
            test_output=[
                ("job_id", "job_1"),
                ("start", "2026-03-24T13:00:00-05:00"),
                ("end", "2026-03-24T15:00:00-05:00"),
                ("previous_start", "2026-03-23T09:00:00-05:00"),
                ("changed", True),
            ],
            test_mock={
                "reschedule": lambda *args: Rescheduled(
                    start="2026-03-24T13:00:00-05:00",
                    end="2026-03-24T15:00:00-05:00",
                    previous_start="2026-03-23T09:00:00-05:00",
                )
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Reschedule Housecall Pro Job",
        )

    @staticmethod
    async def reschedule(
        credentials: HousecallProCredentials, input_data: Input
    ) -> Rescheduled:
        """The visit inside the job is what moves: the docs offer the job's own
        schedule call to integration partners only, not to a company's key."""
        api = HousecallProAPI(credentials)
        job_url = f"{JOBS_URL}/{path_id(input_data.job_id)}"
        job = await api.get(JobRecord, job_url)
        if job.work_status not in ("needs scheduling", "scheduled"):
            status = one_line(job.work_status) or "in an unknown state"
            raise HousecallProError(
                f"This job is {status}, so its schedule was left alone. Change it in "
                "Housecall Pro.",
                422,
            )
        visits = (await api.get(_Appointments, f"{job_url}/appointments")).appointments
        plan = _plan(job, visits)
        zone = await company_zone(api)
        # Shown on the clock at the job's address, as jobs are in every list.
        shown = zone
        if job.schedule and job.schedule.time_zone:
            with suppress(ValueError):
                shown = parse_zone(job.schedule.time_zone)
        start = on_clock(input_data.start, zone)
        if input_data.end:
            end = on_clock(input_data.end, zone)
        elif plan.length:
            end = (start.astimezone(timezone.utc) + plan.length).astimezone(zone)
            end = end.replace(microsecond=0)
        else:
            raise ValueError("Give an end too: this job has no set length yet.")
        check_order(start, end)
        window = input_data.arrival_window_minutes
        if window is None:
            window = plan.arrival_window
        result = Rescheduled(
            start=iso(start.astimezone(shown)),
            end=iso(end.astimezone(shown)),
            previous_start=iso(plan.start.astimezone(shown)) if plan.start else "",
        )
        # Compared in UTC: in the hour that repeats as clocks go back, a time in a
        # zone never equals the same moment with a fixed offset.
        now = (_in_utc(plan.start), _in_utc(plan.end), plan.arrival_window)
        if (_in_utc(start), _in_utc(end), window) == now:
            return result.model_copy(update={"changed": False})
        body: dict[str, Any] = {
            "start_time": utc_text(start),
            "end_time": utc_text(end),
            # Replaces the whole crew, so the present one goes along.
            "dispatched_employees_ids": plan.crew,
        }
        if window is not None:
            body["arrival_window_minutes"] = window
        if plan.appointment_id:
            await api.write(
                _Appointment,
                "PUT",
                f"{job_url}/appointments/{path_id(plan.appointment_id)}",
                body,
            )
        else:
            await api.write(_Appointment, "POST", f"{job_url}/appointments", body)
        return result

    async def run(
        self, input_data: Input, *, credentials: HousecallProCredentials, **kwargs
    ) -> BlockOutput:
        done = await self.reschedule(credentials, input_data)
        yield "job_id", input_data.job_id.strip()
        yield "start", done.start
        yield "end", done.end
        if done.previous_start:
            yield "previous_start", done.previous_start
        yield "changed", done.changed


class _Appointment(BaseModel):
    id: RecordId
    start_time: Moment = None
    end_time: Moment = None
    anytime: bool | None = None
    arrival_window_minutes: int | None = None
    dispatched_employees_ids: list[str] | None = None


class _Appointments(BaseModel):
    appointments: list[_Appointment]


class _Plan(BaseModel):
    """What a job's one visit is now, and what has to stay as it is."""

    appointment_id: str = ""
    crew: list[str] = Field(default_factory=list)
    arrival_window: int | None = None
    start: datetime | None = None
    end: datetime | None = None

    @property
    def length(self) -> timedelta | None:
        return self.end - self.start if self.start and self.end else None


def _plan(job: JobRecord, visits: list[_Appointment]) -> _Plan:
    if len(visits) > 1:
        raise HousecallProError(
            f"This job has {len(visits)} visits. Move the right one in Housecall Pro.",
            422,
        )
    start = job.schedule.start if job.schedule else None
    if not visits:
        if start:
            raise HousecallProError(
                "Housecall Pro does not show the visit behind this job's "
                "schedule, so it was left alone. Move it in Housecall Pro.",
                422,
            )
        return _Plan(crew=[e.id for e in job.assigned_employees or [] if e.id])
    visit = visits[0]
    if visit.dispatched_employees_ids is None:
        raise HousecallProError(
            "Housecall Pro does not show who is assigned to this job, so it was "
            "left alone to keep them on it. Move it in Housecall Pro.",
            422,
        )
    timed = not visit.anytime
    return _Plan(
        appointment_id=visit.id,
        crew=visit.dispatched_employees_ids,
        arrival_window=visit.arrival_window_minutes,
        start=assume_utc(visit.start_time) if timed else None,
        end=assume_utc(visit.end_time) if timed else None,
    )


def _in_utc(moment: datetime | None) -> datetime | None:
    return moment and moment.astimezone(timezone.utc)
