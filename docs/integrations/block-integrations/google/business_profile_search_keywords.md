---
description: List the searches people use to find a business on Google Search and Maps.
layout:
  description:
    visible: false
---

# Google Business Profile Search Keywords
<!-- MANUAL: file_description -->
A block for the searches people use to find a business on Google. The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google.
<!-- END MANUAL -->

## Google Business Profile Get Search Keywords

### What it is
Lists the searches people typed on Google Search and Maps before finding a business, with how many people used each, over the last few months.

### How it works
<!-- MANUAL: how_it_works -->
Fetches the searches people typed before finding the business on Google Search and Maps, from the Business Profile Performance API. Google counts the unique people who used each search in a month and adds the months up; for a search too few people used, it gives only an upper bound, marked below threshold. The block covers whole months, ending with last month, up to six months back. It reads every page Google returns, up to 2,000 searches, before ranking them, and `complete` says whether that was all of them.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| months | How many months to cover, ending with last month | int | No |
| max_keywords | Most keywords to return, the most used first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| keywords | The searches, the most used first | List[SearchKeyword] |
| start_month | The first month covered (YYYY-MM) | str |
| end_month | The last month covered (YYYY-MM) | str |
| complete | False when Google had more searches than the block reads; the list then ranks only those it read | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Local Search Ideas**: See which searches bring people in and use them in the description and posts.

**Name or Need**: Compare how many people search for the business by name and by what it sells.

**Seasonal Demand**: Watch how searches change from month to month.
<!-- END MANUAL -->

---
