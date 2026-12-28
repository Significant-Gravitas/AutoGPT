---
description: Find website form submissions tracked by CallRail.
layout:
  description:
    visible: false
---

# Callrail Forms
<!-- MANUAL: file_description -->
Find the website forms people filled in, with the marketing behind each.
<!-- END MANUAL -->

## Call Rail Find Form Submissions

### What it is
Find the website forms people sent in a period, with their answers, marketing source, lead status and value. Needs form tracking in CallRail.

### How it works
<!-- MANUAL: how_it_works -->
Lists a period's form submissions with the answers given, the source and the lead status, by company if given. `has_more` says when there are more pages.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| period | Days to cover. recent is the past week with today; last_7_days and last_30_days leave today out. Not used when start_date is given | "recent" \| "today" \| "yesterday" \| "last_7_days" \| "last_30_days" \| "this_month" \| "last_month" \| "this_year" \| "last_year" | No |
| start_date | First day to include, instead of a period. CallRail keeps calls and forms for 25 months | str (date) | No |
| end_date | Last day to include, all of it. Empty means up to now | str (date) | No |
| time_zone | Time zone the days are in, e.g. America/Chicago. Empty uses the one set in CallRail for the person who made the API key | str | No |
| company_id | Only this company's forms, by ID from Find CallRail Companies | str | No |
| lead_status | How the lead was scored | "any" \| "good_lead" \| "not_a_lead" \| "not_scored" | No |
| tags | Only forms with any of these tags | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| total | How many match in all, this page and the others together | int |
| forms | Forms, newest first, with the answers and what brought the person to the website | List[CallRailForm] |

### Possible use case
<!-- MANUAL: use_case -->
**New Enquiries**: Add each form submission to a customer list.

**Forms and Calls**: Compare how many enquiries came by form and by phone.
<!-- END MANUAL -->

---
