---
description: Blocks for reading a company's payroll dates and status from Gusto; they never run or change a payroll.
layout:
  description:
    visible: false
---

# Gusto Payrolls
<!-- MANUAL: file_description -->
Blocks for reading a company's payroll dates and status from Gusto; they never run or change a payroll. Each connection covers the one company picked at Gusto's sign-in, so connect again for another company. Self-hosted AutoGPT needs a Gusto app's `GUSTO_CLIENT_ID` and `GUSTO_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A new app's keys reach only Gusto's demo companies and need `GUSTO_USE_DEMO=true`; production keys, which come after Gusto approves the app, need it `false`, and connections made on one stop working on the other until reconnected.
<!-- END MANUAL -->

## Gusto Get Company

### What it is
Get the name and ID of the company selected when connecting Gusto.

### How it works
<!-- MANUAL: how_it_works -->
Reads the connected company from Gusto and returns only its ID and name. There is nothing to choose: the company was fixed when Gusto was connected. It fails with a request to reconnect if Gusto denies access or the connection lacks permission to read the company.
<!-- END MANUAL -->

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| company_id | The connected Gusto company's UUID. | str |
| name | The connected company's name. | str |

### Possible use case
<!-- MANUAL: use_case -->
**Right Company**: Confirm which company is connected before reporting on its payroll.

**Report Heading**: Put the company's name at the top of a payroll calendar.

**Several Businesses**: Label each payroll reminder with the company it is for.
<!-- END MANUAL -->

---

## Gusto List Payrolls

### What it is
List upcoming and past payrolls at the connected Gusto company: pay periods, check dates, submission deadlines and whether each was processed. Covers regular and off-cycle payrolls; no pay amounts.

### How it works
<!-- MANUAL: how_it_works -->
Reads one page of regular and off-cycle payrolls (25 by default, up to 100) with their pay period, check date, submission deadline and whether they were processed; it returns no pay amounts or employee details. With no dates set it covers from 183 days before the end date to 60 days from today. An end date more than 90 days ahead, or a range over 365 days, is refused before Gusto is called, so set `end_date` too when `start_date` is more than about ten months ago. A `company_id` other than the connected company's is also refused.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| company_id | Optional company ID from Get Gusto Company. If supplied, it must match the connection. | str | No |
| start_date | Earliest pay period date to include (YYYY-MM-DD). Defaults to six months before the end date. | str (date) | No |
| end_date | Latest pay period date to include (YYYY-MM-DD). Defaults to 60 days from today so upcoming payrolls are included. At most 90 days ahead and one year after the start date. | str (date) | No |
| processing_status | Which payrolls to include: processed (already submitted, usually past), unprocessed (not yet submitted, usually upcoming), or all. | "all" \| "processed" \| "unprocessed" | No |
| page | Page number to retrieve. | int | No |
| per_page | Number of payrolls per page. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| payrolls | Pay periods, deadlines, check dates and processing status for this page. | List[Payroll] |
| next_page | Next page number, or null after the last page. | int |

### Possible use case
<!-- MANUAL: use_case -->
**Deadline Reminder**: Message the owner the day before an unprocessed payroll must be submitted.

**Payday Calendar**: Add the next two months of check dates to a shared calendar.

**Missed Payroll Check**: Flag any payroll whose deadline has passed and is still unprocessed.
<!-- END MANUAL -->

---
