---
description: A block for adding events to an Outlook calendar, with guests and Teams meetings.
layout:
  description:
    visible: false
---

# Outlook Create Event
<!-- MANUAL: file_description -->
A block for adding events to an Outlook calendar, with guests and Teams meetings. It uses the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve calendar access before anyone can connect.
<!-- END MANUAL -->

## Outlook Create Event

### What it is
Add an event to your Outlook calendar, with guests and a Teams meeting if you like. Microsoft emails every guest an invitation.

### How it works
<!-- MANUAL: how_it_works -->
The block adds the event in your time zone and returns its ID and link. If you add guests, Microsoft emails each of them an invitation; it has no option to invite people quietly. With `add_teams_meeting`, the block first checks that the calendar can hold Teams meetings, so nobody is invited to a meeting without a link. Teams meetings need a work or school account that includes Teams.

If a reply from Microsoft gets lost, the block asks again with the same key, and Microsoft does not create a second event.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| time_zone | Time zone for a start time without a UTC offset, e.g. America/New_York. Empty uses the one in your profile. | str | No |
| event_title | Title of the event | str | Yes |
| start_time | When the event starts | str (date-time) | Yes |
| duration_minutes | How long it lasts | int | No |
| location | Where it is | str | No |
| description | Details for the event, as plain text or HTML | str | No |
| guest_emails | Email addresses to invite. Microsoft always emails guests an invitation. | List[str] | No |
| add_teams_meeting | Add a Microsoft Teams meeting, on work and school accounts | bool | No |
| reminder_minutes | Minutes before the start to remind you; empty uses your default | int | No |
| calendar | Calendar name; empty uses your main calendar | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| event_id | ID of the event | str |
| event_link | Opens the event in Outlook | str |
| meeting_link | Link to join the Teams meeting, once Microsoft has made it. Read Outlook Calendar Events shows it if it is not here yet. | str |

### Possible use case
<!-- MANUAL: use_case -->
**Book a site visit**: Add an event with the customer as a guest once they pick a time.

**Online consultations**: Create a Teams meeting and send its link in a reply.
<!-- END MANUAL -->

---
