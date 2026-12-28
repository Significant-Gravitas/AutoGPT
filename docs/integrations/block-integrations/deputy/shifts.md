---
description: List scheduled shifts in Deputy by date, location and person.
layout:
  description:
    visible: false
---

# Deputy Shifts
<!-- MANUAL: file_description -->
See who is scheduled in Deputy, when and where.
<!-- END MANUAL -->

## Deputy List Shifts

### What it is
List the shifts in Deputy that start on some days, open and draft ones included, by location or person. Shows only what the connected person may see in Deputy.

### How it works
<!-- MANUAL: how_it_works -->
Returns the shifts that start on the days given, by the date at each location, so a night shift belongs to the day it starts. They can be narrowed to a location, a person, open shifts or drafts. `has_more` says when the list was cut short.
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
| filled | open: only shifts staff can claim. assigned: only shifts someone has | "any" \| "open" \| "assigned" | No |
| published | draft: only shifts staff can't see yet | "any" \| "published" \| "draft" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when the list was cut short and there may be more | bool |
| next_offset | Pass as offset for the next page; left out on the last page | int |
| shifts | Earliest start first | List[Shift] |

### Possible use case
<!-- MANUAL: use_case -->
**Daily Brief**: Send a manager today's shifts each morning.

**Open Shifts**: Spot shifts this week that nobody has taken.

**Unpublished Drafts**: Find drafts for next week that staff can't see yet.
<!-- END MANUAL -->

---
