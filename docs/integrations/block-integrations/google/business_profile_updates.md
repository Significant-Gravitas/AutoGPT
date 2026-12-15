---
description: Change a business's opening hours, holiday hours, description, website, phone numbers and open status on Google Search and Maps.
layout:
  description:
    visible: false
---

# Google Business Profile Updates
<!-- MANUAL: file_description -->
Blocks that change what Google Search and Maps show about a business: its opening hours, holiday hours, description, website, phone numbers and whether it is open. The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google.
<!-- END MANUAL -->

## Google Business Profile Update Hours

### What it is
Changes the opening hours Google Search and Maps show for a business: the regular weekly hours, and special hours for holidays and other dates. Days and dates you don't mention keep their hours.

### How it works
<!-- MANUAL: how_it_works -->
Reads the location's current hours, applies the change with Google's Business Information API, then reads the location back. A day in regular hours replaces only that day: name a day twice for a split day (09:00 to 12:00 and 13:00 to 17:00), or mark it closed. Times can be written as `09:00`, `17:30` or `5pm`, and a closing time earlier than the opening time runs past midnight. Special hours replace whatever a date had, and dates in remove special dates go back to the regular hours. Google takes special hours shorter than a full day, so a date open all day is 00:00 to 23:59, and hours that run past midnight must end by 11:59 the next morning.

The block refuses a change that would leave no opening hours at all; to show a business as closed, use Update Google Business Profile Info with `CLOSED_TEMPORARILY`. Google may review a change before it goes live, which the location's `has_pending_edits` shows.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| regular_hours | New hours for the days named, e.g. MONDAY 09:00 to 17:00. Name a day twice for a break, or mark it closed. Other days keep their hours | List[OpeningHours] | No |
| special_hours | Hours for dates that differ, such as holidays; each replaces that date's | List[SpecialHours] | No |
| remove_special_dates | Dates (YYYY-MM-DD) to put back on the regular hours | List[str] | No |
| replace_all_regular_hours | Make regular_hours the whole week: days not named become closed | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| location | The location as it reads after the change | BusinessLocation |

### Possible use case
<!-- MANUAL: use_case -->
**Holiday Hours**: Mark the business closed on public holidays, or set short hours on Christmas Eve.

**Seasonal Schedules**: Switch to summer opening hours on a set date.

**Last-Minute Changes**: Close early for a staff event or bad weather and keep Google Maps right.
<!-- END MANUAL -->

---

## Google Business Profile Update Info

### What it is
Changes what Google Search and Maps show about a business: its description, website, phone numbers, or whether it is open or temporarily closed. Fields left blank keep their current values.

### How it works
<!-- MANUAL: how_it_works -->
Changes only the fields you fill in and keeps the rest. Google stores the main and extra phone numbers together, so a new main number keeps the extra ones, and the reverse; a status change keeps the opening date. `CLOSED_TEMPORARILY` shows the business as temporarily closed on Search and Maps until it is set to `OPEN` again. Google limits how often some fields can change in a day and may review changes before they go live.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| description | New business description; blank keeps the current one | str | No |
| website | New website link; blank keeps the current one | str | No |
| primary_phone | New main phone number, e.g. +1 217-555-0100 | str | No |
| additional_phones | New extra phone numbers, up to two; empty keeps the current ones | List[str] | No |
| open_status | Mark the business temporarily closed, or open again | "OPEN" \| "CLOSED_TEMPORARILY" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| location | The location as it reads after the change | BusinessLocation |

### Possible use case
<!-- MANUAL: use_case -->
**Temporary Closures**: Mark the business temporarily closed during a renovation, then open again.

**Keep Details Current**: Update the phone number or website after a move or a new booking system.

**Refresh the Description**: Rewrite the business description for a new season or service.
<!-- END MANUAL -->

---
