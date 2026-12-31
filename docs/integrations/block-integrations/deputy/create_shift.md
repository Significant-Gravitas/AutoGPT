---
description: Add a draft shift to a Deputy schedule.
layout:
  description:
    visible: false
---

# Deputy Create Shift
<!-- MANUAL: file_description -->
Add a shift to a Deputy schedule as a draft. It works on the Deputy account someone connected through Deputy's sign-in, with that person's access; self-hosted AutoGPT needs a Deputy app's `DEPUTY_CLIENT_ID` and `DEPUTY_CLIENT_SECRET` (see the backend's `.env.default`), or the Deputy blocks stay disabled.
<!-- END MANUAL -->

## Deputy Create Shift

### What it is
Add a shift to a Deputy schedule as an unpublished draft. Staff are not told until it is published. Deputy's own checks, such as leave and unavailability, are never overridden.

### How it works
<!-- MANUAL: how_it_works -->
Finds the area by name or ID; if several locations have an area with that name, it asks for the location instead of picking one. The times are read as the clock at the location, in the time zone Deputy has for it, or the one in `time_zone`. An end time earlier than the start means the next day. Leave the employee out to make an open shift.

The shift is always saved as an unpublished draft, so staff don't see it and aren't told. Deputy's own checks on leave and availability stay on, and any warning it gives is in `warning`. The change is sent once: if Deputy's reply is lost, the error says to check the schedule before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| area | Name or ID of the area, from List Deputy Locations | str | Yes |
| location | Location name or ID. Only needed when several locations have an area with this name | str | No |
| day | The day the shift starts | str (date) | Yes |
| start_time | Start time at the location, such as 09:00 | str (time) | Yes |
| end_time | End time at the location. One earlier than the start means the next day | str (time) | Yes |
| employee | Name or ID of who works it. Left out, it is an open shift that staff can claim once it is published | str | No |
| meal_break_minutes | Length of the meal break, if any | int | No |
| note | A note staff see on the shift | str | No |
| time_zone | Such as America/Chicago. Left out, the location's own time zone in Deputy is used | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| shift_id | Pass to Publish Deputy Shifts when it is ready | int |
| shift | The shift as Deputy saved it | Shift |
| warning | Deputy's warning about the shift, when it has one | str |

### Possible use case
<!-- MANUAL: use_case -->
**Weekly Schedule**: Draft next week's shifts from a spreadsheet, then look them over in Deputy before publishing.

**Cover for Leave**: When leave is approved, add an open shift for the hours that need covering.

**Busy Days**: Add extra shifts for the days with the most bookings.
<!-- END MANUAL -->

---
