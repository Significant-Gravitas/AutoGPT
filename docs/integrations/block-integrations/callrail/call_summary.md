---
description: Count CallRail calls by marketing source, campaign or keyword.
layout:
  description:
    visible: false
---

# Callrail Call Summary
<!-- MANUAL: file_description -->
See which marketing makes customers call.
<!-- END MANUAL -->

## Call Rail Call Summary

### What it is
Count a period's calls by marketing source, campaign, keyword or another group: answered, missed, first-time callers, average length and good leads. Shows which marketing makes customers call.

### How it works
<!-- MANUAL: how_it_works -->
Counts a period's calls by source, campaign, keyword, landing page, referrer, tracker or company: all calls, answered, missed, first-time callers, average length and good leads. Groups with the most calls come first. `ungrouped_calls` counts calls that are in the total but in none of the groups, such as those without a campaign.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| period | Days to cover. recent is the past week with today; last_7_days and last_30_days leave today out. Not used when start_date is given | "recent" \| "today" \| "yesterday" \| "last_7_days" \| "last_30_days" \| "this_month" \| "last_month" \| "this_year" \| "last_year" | No |
| start_date | First day to include, instead of a period. CallRail keeps calls and forms for 25 months | str (date) | No |
| end_date | Last day to include, all of it. Empty means up to now | str (date) | No |
| time_zone | Time zone the days are in, e.g. America/Chicago. Empty uses the one set in CallRail for the person who made the API key | str | No |
| direction | inbound is customers calling you | "any" \| "inbound" \| "outbound" | No |
| min_duration_seconds | Only calls at least this long | int | No |
| company_id | Only this company's calls, by ID from Find CallRail Companies | str | No |
| tracker_id | Only calls to this tracker, by ID from Find CallRail Trackers | str | No |
| group_by | What to compare calls by | "source" \| "campaign" \| "keywords" \| "landing_page" \| "referrer" \| "tracker" \| "company" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| totals | All calls in the period. leads counts those marked as good | CallCounts |
| groups | The same counts for each group, most calls first | List[CallGroup] |
| ungrouped_calls | Calls in the totals that are in none of the groups | int |
| first_day | First day counted | str |
| last_day | Last day counted | str |
| time_zone | The time zone the days are in | str |

### Possible use case
<!-- MANUAL: use_case -->
**Ad Report**: Send the owner a weekly count of calls and good leads per ad source.

**Budget Check**: Compare campaigns before moving money between them.
<!-- END MANUAL -->

---
