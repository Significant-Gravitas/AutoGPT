---
description: List shipments in ShipStation and what is waiting to go out.
layout:
  description:
    visible: false
---

# ShipStation Shipments
<!-- MANUAL: file_description -->
List the shipments in a ShipStation account.
<!-- END MANUAL -->

## Ship Station List Shipments

### What it is
List the shipments (orders) that came into ShipStation on some days, with their status, items and destination. Tracking numbers are on labels and fulfillments.

### How it works
<!-- MANUAL: how_it_works -->
Lists the shipments that came into ShipStation on the days given, with their status, items and destination, by status or order number if given. Tracking numbers are on labels and fulfillments. Days are in the time zone you give, and the last day counts whole. ShipStation lists at most 10,000, so use a shorter period for more. `has_more` says when there are more pages.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| start_date | First day to include. Empty means from the start | str (date) | No |
| end_date | Last day to include, all of it. Empty means up to now | str (date) | No |
| time_zone | The shop's time zone, e.g. America/Chicago. Needed with a date, since ShipStation doesn't say where the shop is | str | No |
| status | pending: still needs a label | "any" \| "pending" \| "processing" \| "label_purchased" \| "cancelled" | No |
| order_number | Only the shipments of this order | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total | How many match in all, this page and the others together | int |
| has_more | True when there are more pages | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| shipments | Newest first, by when ShipStation got them | List[ShipStationShipment] |

### Possible use case
<!-- MANUAL: use_case -->
**Waiting to Ship**: Send the packing table a list of what goes out today.

**Stuck Orders**: Find shipments that have been pending for more than two days.
<!-- END MANUAL -->

---
