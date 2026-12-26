---
description: A block for finding the free times in an Outlook calendar.
layout:
  description:
    visible: false
---

# Outlook Free Times
<!-- MANUAL: file_description -->
A block for finding the free times in an Outlook calendar. It uses the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve calendar access before anyone can connect.
<!-- END MANUAL -->

## Outlook Find Free Times

### What it is
Find the free times in your Outlook calendar, within the hours you offer, and when you are busy. It looks at one calendar and ignores events you declined or marked as free.

### How it works
<!-- MANUAL: how_it_works -->
The block reads every event in the range and works out the gaps, within the hours you offer on each day. Events marked busy or away take up time; events marked free or working elsewhere do not, and neither do cancelled or declined ones. Tentative events count as busy unless you turn that off. An all-day event marked busy blocks its whole day.

It looks at one calendar, your main one unless you name another, and works on personal accounts too.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| start_time | Start of the range, now if left out. Without a UTC offset it is read as local time in time_zone. | str (date-time) | No |
| calendar | Calendar name; empty uses your main calendar | str | No |
| time_zone | Time zone for the times given and returned, e.g. America/New_York. Empty uses the one in your profile. | str | No |
| time_range_days | Number of days to look ahead | int | No |
| minimum_minutes | Shortest free time worth listing | int | No |
| day_starts | Earliest time of day to offer, e.g. 09:00 | str (time) | No |
| day_ends | Latest time of day to offer, e.g. 17:00 | str (time) | No |
| include_weekends | Offer free times on Saturday and Sunday too | bool | No |
| tentative_is_busy | Treat events marked tentative as busy | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| free_times | When you are free, earliest first | List[TimeSlot] |
| busy_times | When you are busy at any hour in the range, with overlapping events joined together | List[TimeSlot] |

### Possible use case
<!-- MANUAL: use_case -->
**Offer appointment times**: Reply to a booking request with three times you are free this week.

**Safe booking**: Check that a time is still free before creating an event.
<!-- END MANUAL -->

---
