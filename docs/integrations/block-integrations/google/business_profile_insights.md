---
description: Report how people find and contact a business on Google Search and Maps, from profile views to calls, website clicks and direction requests.
layout:
  description:
    visible: false
---

# Google Business Profile Insights
<!-- MANUAL: file_description -->
A block for how people find and contact a business on Google Search and Maps. The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google.
<!-- END MANUAL -->

## Google Business Profile Get Performance

### What it is
Reports how people found and contacted a business on Google Search and Maps: profile views by device, calls, website clicks, direction requests, messages, bookings and food orders, day by day, with totals compared to the period before.

### How it works
<!-- MANUAL: how_it_works -->
Fetches daily figures from Google's Business Profile Performance API: profile views on Search and Maps by device, calls, website clicks, direction requests, messages, bookings and food orders. Google's figures arrive three to six days late, so the period ends five days ago unless you give an end date, and Google keeps about 18 months of them. The block returns each day's figures, the totals and, unless you turn it off, the totals for the same number of days just before. A day Google has no figure for counts as zero.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| days | How many days to report, ending 5 days ago (Google's figures arrive a few days late) | int | No |
| start_date | First day (YYYY-MM-DD); overrides days | str | No |
| end_date | Last day (YYYY-MM-DD) | str | No |
| compare_to_previous_period | Also report the same number of days just before | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| totals | Totals for the period | BusinessMetrics |
| daily | Each day's figures | List[DailyBusinessMetrics] |
| previous_totals | Totals for the period before, when compared | BusinessMetrics |
| start_date | The period's first day | str |
| end_date | The period's last day | str |

### Possible use case
<!-- MANUAL: use_case -->
**Monthly Report**: Send the owner the month's views, calls and direction requests against the month before.

**Campaign Check**: Compare calls and website clicks before and after a promotion.

**Spot a Drop**: Notice when views from Maps fall and check the listing for problems.
<!-- END MANUAL -->

---
