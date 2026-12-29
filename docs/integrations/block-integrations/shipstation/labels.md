---
description: List shipping labels bought in ShipStation.
layout:
  description:
    visible: false
---

# ShipStation Labels
<!-- MANUAL: file_description -->
List the labels bought in a ShipStation account.
<!-- END MANUAL -->

## Ship Station List Labels

### What it is
List the shipping labels bought in ShipStation on some days, with cost, tracking number and where the package is. Also finds the label of a shipment or a tracking number.

### How it works
<!-- MANUAL: how_it_works -->
Lists labels for a period or one shipment, with status, carrier, tracking number, cost and the link to print. Label links work for 90 days, and anyone who has one can open it. `is_test` marks sandbox labels. `has_more` says when there are more pages.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| start_date | First day to include. Empty means from the start | str (date) | No |
| end_date | Last day to include, all of it. Empty means up to now | str (date) | No |
| time_zone | The shop's time zone, e.g. America/Chicago. Needed with a date, since ShipStation doesn't say where the shop is | str | No |
| status | completed: bought and not voided | "any" \| "processing" \| "completed" \| "error" \| "voided" | No |
| shipment_id | Only the labels of this shipment | str | No |
| tracking_number | Only the label with this tracking number | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total | How many match in all, this page and the others together | int |
| has_more | True when there are more pages | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| labels | Newest first, by when they were made | List[ShipStationLabel] |

### Possible use case
<!-- MANUAL: use_case -->
**Postage Costs**: Add up what was spent on labels last month.

**Unused Labels**: Find labels never scanned by the carrier, to void them in time.
<!-- END MANUAL -->

---
