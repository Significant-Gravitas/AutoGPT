---
description: List what a shop has shipped, with tracking numbers.
layout:
  description:
    visible: false
---

# ShipStation Fulfillments
<!-- MANUAL: file_description -->
List the orders ShipStation has marked as shipped.
<!-- END MANUAL -->

## Ship Station List Fulfillments

### What it is
List the orders marked as shipped in ShipStation on some days, with status and tracking number. Labels bought in ShipStation are in List ShipStation Labels.

### How it works
<!-- MANUAL: how_it_works -->
Lists the orders marked as shipped on the days given, with their status and tracking number. Labels bought in ShipStation are in List ShipStation Labels instead. Days are in the time zone you give, since ShipStation doesn't say where the shop is, and the last day counts whole. `has_more` says when there are more pages.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| start_date | First day to include. Empty means from the start | str (date) | No |
| end_date | Last day to include, all of it. Empty means up to now | str (date) | No |
| time_zone | The shop's time zone, e.g. America/Chicago. Needed with a date, since ShipStation doesn't say where the shop is | str | No |
| order_number | Only the fulfillments of this order | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total | How many match in all, this page and the others together | int |
| has_more | True when there are more pages | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| fulfillments | Newest first, by when they were marked as shipped | List[ShipStationFulfillment] |

### Possible use case
<!-- MANUAL: use_case -->
**Shipped Elsewhere**: Follow orders whose label was not bought in ShipStation.

**Order Sheet**: Copy tracking numbers into a spreadsheet.
<!-- END MANUAL -->

---
