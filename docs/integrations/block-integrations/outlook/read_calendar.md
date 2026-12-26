---
description: A block for listing the events in an Outlook calendar.
layout:
  description:
    visible: false
---

# Outlook Read Calendar
<!-- MANUAL: file_description -->
A block for listing the events in an Outlook calendar. It uses the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve calendar access before anyone can connect.
<!-- END MANUAL -->

## Outlook Read Events

### What it is
List events in your Outlook calendar over a range of days. A repeating event appears once for each time it happens. Cancelled events are left out.

### How it works
<!-- MANUAL: how_it_works -->
The block reads the calendar for the days you ask for. A repeating event appears once for each time it happens, with its own ID. Times come back in your time zone with their UTC offset, so an event keeps its local time when the clocks change. All-day events come back as dates, and their end is the day after the last one.

Cancelled events are left out, as are events you declined unless you ask for them. `search_term` is checked on each page of results, so a page can hold fewer events than you asked for and still come with a `next_page_token`.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| start_time | Start of the range, now if left out. Without a UTC offset it is read as local time in time_zone. | str (date-time) | No |
| calendar | Calendar name; empty uses your main calendar | str | No |
| time_zone | Time zone for the times given and returned, e.g. America/New_York. Empty uses the one in your profile. | str | No |
| time_range_days | Number of days to look ahead | int | No |
| max_events | Most events to return | int | No |
| search_term | Only events with this in their title, place, people or the start of their details | str | No |
| include_declined_events | Include events you've declined | bool | No |
| page_token | next_page_token from an earlier run, for the events after it. Keep every other input unchanged. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| event | Each event, one at a time | OutlookEvent |
| events | The events, earliest first. An all-day event can fall on the page before or after its place in that order | List[OutlookEvent] |
| next_page_token | Pass as page_token for more. It can be there even when fewer events than asked for came back. | str |

### Possible use case
<!-- MANUAL: use_case -->
**Tomorrow's jobs**: Email the crew a list of tomorrow's appointments every afternoon.

**Meeting preparation**: Look up who is coming to the next meeting and find their recent emails.
<!-- END MANUAL -->

---
