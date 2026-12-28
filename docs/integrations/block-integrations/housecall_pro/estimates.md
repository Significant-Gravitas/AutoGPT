---
description: List estimates in Housecall Pro with their options and approvals.
layout:
  description:
    visible: false
---

# Housecall Pro Estimates
<!-- MANUAL: file_description -->
See the estimates in a Housecall Pro account and which options customers approved.
<!-- END MANUAL -->

## Housecall Pro List Estimates

### What it is
List Housecall Pro estimates for a period, a customer or a status, with each option's price and whether it was approved. They come most recently created first. A period covers estimates whose visit starts in it, so it leaves out unscheduled ones.

### How it works
<!-- MANUAL: how_it_works -->
Lists estimates for a period, a customer or a status, newest first, each with its options, prices and approvals. With days given, only estimates whose visit starts on them are listed, by the company's own calendar, so unscheduled ones are left out. `has_more` with `next_page` gives the next page. It can't approve or decline an option.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run, for the next page. Keep the other inputs the same | int | No |
| start_date | First day, on the company's calendar. With a day given, only ones scheduled to start in the period are listed | str (date) | No |
| end_date | Last day, all of it included | str (date) | No |
| customer_id | Only this customer's, by ID from Find Housecall Pro Customers | str | No |
| status | Only these statuses; empty for all of them. The results name some of them differently: needs scheduling is unscheduled, and complete rated or unrated is completed | List["unscheduled" \| "scheduled" \| "in_progress" \| "completed" \| "canceled"] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total_count | How many match in all, counting the ones on other pages | int |
| has_more | True when there are more pages after this one | bool |
| next_page | Pass as page for the next page; left out on the last page | int |
| estimates | Estimates with their options, prices and approvals | List[HousecallProEstimate] |

### Possible use case
<!-- MANUAL: use_case -->
**Follow Up**: Find estimates nobody has approved after a week, and draft a message to each customer.

**Sales Report**: Add up what was quoted and approved this month.
<!-- END MANUAL -->

---
