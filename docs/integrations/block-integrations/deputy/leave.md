---
description: List leave requests in Deputy by date, person and status.
layout:
  description:
    visible: false
---

# Deputy Leave
<!-- MANUAL: file_description -->
See who asked for time off in Deputy and what was decided.
<!-- END MANUAL -->

## Deputy List Leave Requests

### What it is
List the leave requests in Deputy that touch any of some days, with their dates and status. Leaves out the reason and type of leave. Shows only what the connected person may see in Deputy.

### How it works
<!-- MANUAL: how_it_works -->
Returns the requests that touch any of the days given, including those that start earlier or end later, with their dates, hours and status. The reason and the type of leave are left out, since they can be private. `has_more` says when the list was cut short.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| limit | The most to return at once | int | No |
| offset | next_offset from the last run, for the next page. Keep the other inputs the same | int | No |
| start_date | First day to include, as the calendar reads at each location | str (date) | Yes |
| end_date | Last day to include. Left out, it covers the first day only | str (date) | No |
| status | approved: also when only the dates are approved | "any" \| "awaiting_approval" \| "approved" \| "declined" \| "cancelled" | No |
| location | Location name or ID. Left out, it covers every location | str | No |
| employee | Employee name or ID. Left out, it covers everyone | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when the list was cut short and there may be more | bool |
| next_offset | Pass as offset for the next page; left out on the last page | int |
| leave_requests | Earliest first day first | List[LeaveRequest] |

### Possible use case
<!-- MANUAL: use_case -->
**Before Scheduling**: See who is away before drafting next week's shifts.

**Pending Requests**: Remind a manager each morning about requests still waiting for a decision.

**Team Calendar**: Copy approved leave into a shared calendar.
<!-- END MANUAL -->

---
