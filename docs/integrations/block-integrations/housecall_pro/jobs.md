---
description: List, create and reschedule jobs in Housecall Pro.
layout:
  description:
    visible: false
---

# Housecall Pro Jobs
<!-- MANUAL: file_description -->
List, create and reschedule jobs in Housecall Pro.
<!-- END MANUAL -->

## Housecall Pro Create Job

### What it is
Create a job in Housecall Pro for a customer and address that are already there. With a start and end it goes on the schedule, and Housecall Pro may text and email the customer that it is booked; that depends on the notification settings in Housecall Pro and can't be turned off here. Without them it waits unscheduled. Housecall Pro may assign an employee itself; the job's crew shows who. Every run adds another job.

### How it works
<!-- MANUAL: how_it_works -->
Creates a job for a customer and one of their addresses, both by ID. With a start and an end, read as the clock at the company, it goes on the schedule, and Housecall Pro may text and email the customer, depending on the notification settings there. Without them it waits unscheduled. Times are the company's own; for a customer in another time zone, give the time with their UTC offset. Housecall Pro may assign an employee itself, and the job's crew shows who.

Every run adds another job, and the change is sent once: if Housecall Pro's reply is lost, the error says to check there before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| customer_id | Customer ID from Find Housecall Pro Customers or Create Housecall Pro Customer | str | Yes |
| address_id | ID of the customer's service address, from the same block | str | Yes |
| start | Start, as the clock reads at the company, such as 2026-03-23T09:00. For a customer in another time zone, add theirs, such as 2026-03-23T09:00-07:00. Left out, the job waits to be scheduled | str (date-time) | No |
| end | End. Needed when there is a start | str (date-time) | No |
| arrival_window_minutes | How long after the start the crew may arrive, in minutes | int | No |
| line_items | What the job is for, with quantities and prices | List[JobLineItem] | No |
| notes | Notes to put on the job | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| job | The job as it was saved | HousecallProJob |
| job_id | ID of the new job | str |
| job_number | The job's number in Housecall Pro | str |

### Possible use case
<!-- MANUAL: use_case -->
**Booked Online**: Put an accepted online booking on the schedule.

**Yearly Service**: Create unscheduled jobs for customers due a yearly check, for the office to place.
<!-- END MANUAL -->

---

## Housecall Pro List Jobs

### What it is
List Housecall Pro jobs for a period, a customer or a status, with schedule, address, crew, total and what is still owed. They come most recently created first, not in order of schedule. A period covers jobs that start in it, so it leaves out unscheduled jobs and ones already under way before it.

### How it works
<!-- MANUAL: how_it_works -->
Lists jobs for a period, a customer or a status, most recently created first, with schedule, address, crew, total and what is still owed. A period covers jobs that start on those days by the company's own calendar, so it leaves out unscheduled jobs and ones already under way before it. `has_more` with `next_page` gives the next page.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run, for the next page. Keep the other inputs the same | int | No |
| start_date | First day, on the company's calendar. With a day given, only ones scheduled to start in the period are listed | str (date) | No |
| end_date | Last day, all of it included | str (date) | No |
| customer_id | Only this customer's, by ID from Find Housecall Pro Customers | str | No |
| status | Only these statuses; empty for all of them. The results name some of them differently: needs scheduling is unscheduled, and complete rated or unrated is completed | List["unscheduled" \| "scheduled" \| "in_progress" \| "completed" \| "canceled"] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total_count | How many match in all, counting the ones on other pages | int |
| has_more | True when there are more pages after this one | bool |
| next_page | Pass as page for the next page; left out on the last page | int |
| jobs | Jobs with status, schedule, address, crew and amounts | List[HousecallProJob] |

### Possible use case
<!-- MANUAL: use_case -->
**Morning Brief**: Send the team today's jobs with addresses.

**Waiting to Schedule**: List jobs that have no time yet.
<!-- END MANUAL -->

---

## Housecall Pro Reschedule Job

### What it is
Move a Housecall Pro job to a new time, or put an unscheduled one on the schedule. The assigned employees stay the same. Housecall Pro may text and email the customer and alert the assigned employees, or send nothing; that can't be set here, so don't count on it to tell the customer. It refuses jobs with several visits, and ones already started, finished or canceled.

### How it works
<!-- MANUAL: how_it_works -->
Moves the job's visit to a new time, or gives an unscheduled job its first one. Without an end, the job stays as long as it was. The crew stays the same, and so does the arrival window unless a new one is given. Housecall Pro takes the whole crew list with a move, so a crew change made at the same moment can be undone. Housecall Pro may text and email the customer and alert the crew, or send nothing, so don't count on it to tell the customer. Times are read as the clock at the company, and shown on the clock at the job's address.

Jobs with several visits are refused, and so are ones already started, finished or canceled. If the job is already at that time, nothing is sent and `changed` is false.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| job_id | Job ID from List Housecall Pro Jobs | str | Yes |
| start | New start, as the clock reads at the company, such as 2026-03-23T09:00. For a customer in another time zone, add theirs, such as 2026-03-23T09:00-07:00 | str (date-time) | Yes |
| end | New end. Left out, the job stays as long as it was; a job with no time yet needs one | str (date-time) | No |
| arrival_window_minutes | New arrival window. Left out, it stays as it was | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| job_id | ID of the job | str |
| start | The job's start now | str |
| end | The job's end now | str |
| previous_start | The start it had before; left out when it had none | str |
| changed | False when the job was already at this time | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Customer Request**: Move a job when a customer writes to ask for another day.

**Weather Delay**: Push outdoor jobs back when rain is forecast.
<!-- END MANUAL -->

---
