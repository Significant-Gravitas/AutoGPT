---
description: Blocks for changing and cancelling events in an Outlook calendar.
layout:
  description:
    visible: false
---

# Outlook Change Calendar
<!-- MANUAL: file_description -->
Blocks for changing and cancelling events in an Outlook calendar. They use the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve calendar access before anyone can connect.
<!-- END MANUAL -->

## Outlook Cancel Event

### What it is
Cancel an event you organized in Outlook. It is taken off your calendar and Microsoft emails any guests that it is cancelled.

### How it works
<!-- MANUAL: how_it_works -->
The block takes the event off your calendar. If it has guests, Microsoft emails them that it is cancelled, with your note. An event without guests is simply deleted. You can cancel only events you organized. For a repeating event, the ID from Read Outlook Calendar Events cancels that one day.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| event_id | Event ID from Read Outlook Calendar Events. For a repeating event it is that one day's, not the whole series. | str | Yes |
| message | A note for the guests about why it is cancelled | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| event_title | Title of the cancelled event | str |
| guests_notified | Guests Microsoft is emailing about it; empty if it had none | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**Bad weather**: Cancel the day's outdoor jobs with a note about rebooking.

**Customer cancellations**: Free up the calendar when a customer writes to say they can't make it.
<!-- END MANUAL -->

---

## Outlook Update Event

### What it is
Change the title, time, length or place of an event you organized in Outlook, or invite more people. Microsoft emails guests about the change.

### How it works
<!-- MANUAL: how_it_works -->
Only what you fill in changes. A new start keeps the event's length, and a new length keeps its start. `add_guest_emails` invites more people and keeps the ones already there. Microsoft emails the guests about the change.

You can change only events you organized. For a repeating event, the ID from Read Outlook Calendar Events changes that one day.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| time_zone | Time zone for a start time without a UTC offset, e.g. America/New_York. Empty uses the one in your profile. | str | No |
| event_id | Event ID from Read Outlook Calendar Events. For a repeating event it is that one day's, not the whole series. | str | Yes |
| event_title | New title; empty leaves it as it is | str | No |
| start_time | New start; empty leaves it as it is | str (date-time) | No |
| duration_minutes | New length; empty leaves it as it is | int | No |
| location | New place; empty leaves it as it is | str | No |
| add_guest_emails | More people to invite; those already invited stay | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| event_id | ID of the event | str |
| event_link | Opens the event in Outlook | str |

### Possible use case
<!-- MANUAL: use_case -->
**Reschedule**: Move an appointment when a customer replies asking for another day.

**Bring someone in**: Invite a colleague to a meeting that is already booked.
<!-- END MANUAL -->

---
