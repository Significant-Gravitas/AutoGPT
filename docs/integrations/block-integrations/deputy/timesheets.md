---
description: List Deputy timesheets with hours and approval.
layout:
  description:
    visible: false
---

# Deputy Timesheets
<!-- MANUAL: file_description -->
See the hours worked in Deputy and whether they are approved.
<!-- END MANUAL -->

## Deputy List Timesheets

### What it is
List the timesheets in Deputy that start on some days, with hours and whether they are approved, by location or person. Leaves out discarded ones and all pay amounts. Shows only what the connected person may see in Deputy.

### How it works
<!-- MANUAL: how_it_works -->
Returns the timesheets that start on the days given, with their hours, approval and the shift they belong to. One still running has no end or hours yet. Discarded timesheets and all pay amounts are left out. `has_more` says when the list was cut short.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| limit | The most to return at once | int | No |
| offset | next_offset from the last run, for the next page. Keep the other inputs the same | int | No |
| start_date | First day to include, as the calendar reads at each location | str (date) | Yes |
| end_date | Last day to include. Left out, it covers the first day only | str (date) | No |
| location | Location name or ID. Left out, it covers every location | str | No |
| employee | Employee name or ID. Left out, it covers everyone | str | No |
| approval | Only timesheets at this stage | "any" \| "in_progress" \| "awaiting_approval" \| "approved" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when the list was cut short and there may be more | bool |
| next_offset | Pass as offset for the next page; left out on the last page | int |
| timesheets | Earliest start first | List[Timesheet] |

### Possible use case
<!-- MANUAL: use_case -->
**Before Payroll**: List timesheets still waiting for approval the day before the pay run.

**Planned or Worked**: Compare hours worked with the hours scheduled.

**Long Days**: Flag anyone who worked more than a set number of hours.
<!-- END MANUAL -->

---
