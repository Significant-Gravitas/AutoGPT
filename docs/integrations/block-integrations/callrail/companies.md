---
description: Look up CallRail companies and trackers.
layout:
  description:
    visible: false
---

# CallRail Companies
<!-- MANUAL: file_description -->
Look up the companies and tracking numbers in a CallRail account, with the IDs the other CallRail blocks take.
<!-- END MANUAL -->

## Call Rail Find Companies

### What it is
Find the companies in a CallRail account. A company is one business, location or client; its ID narrows calls and forms to it.

### How it works
<!-- MANUAL: how_it_works -->
Lists the companies the API key can see, with their IDs, by part of a name if given. `has_more` says when there are more pages.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| name | Words in the name; empty finds all of them | str | No |
| status | Whether it is in use | "active" \| "disabled" \| "any" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| total | How many match in all, this page and the others together | int |
| companies | Companies, by name | List[CallRailCompany] |

### Possible use case
<!-- MANUAL: use_case -->
**Agencies**: Loop over client companies to send each its own call report.
<!-- END MANUAL -->

---

## Call Rail Find Trackers

### What it is
Find a CallRail account's trackers: the phone numbers shown in each ad, listing or website, and the phone they ring. A tracker's ID narrows calls to it.

### How it works
<!-- MANUAL: how_it_works -->
Lists the trackers, which are CallRail's tracking numbers, with their IDs, names and sources, by company if given. `has_more` says when there are more pages.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| name | Words in the name; empty finds all of them | str | No |
| status | Whether it is in use | "active" \| "disabled" \| "any" | No |
| company_id | Only this company's trackers, by ID from Find CallRail Companies | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| total | How many match in all, this page and the others together | int |
| trackers | Trackers, by name | List[CallRailTracker] |

### Possible use case
<!-- MANUAL: use_case -->
**Number List**: Check which tracking number belongs to which ad.

**One Campaign**: Find a tracker's ID to list only its calls.
<!-- END MANUAL -->

---
