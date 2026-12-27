---
description: List stock levels kept in ShipStation.
layout:
  description:
    visible: false
---

# ShipStation Inventory
<!-- MANUAL: file_description -->
See the stock levels a shop keeps in ShipStation.
<!-- END MANUAL -->

## Ship Station List Inventory

### What it is
List how many of each product are on hand, promised to orders and available, for products whose stock is kept in ShipStation.

### How it works
<!-- MANUAL: how_it_works -->
Lists each product's stock by SKU: on hand, promised to orders and available. It covers only products whose stock is kept in ShipStation, which may differ from the online store's own count. `has_more` says when there is more.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| sku | Only the product with this SKU | str | No |
| count_by | One line per product and warehouse, or per shelf location | "warehouse" \| "location" | No |
| cursor | next_cursor from the last run, for the next page. The other inputs then stay as they were in that run | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total | How many match in all, this page and the others together | int |
| has_more | True when there are more pages | bool |
| inventory | Stock levels, in ShipStation's order | List[ShipStationStock] |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |

### Possible use case
<!-- MANUAL: use_case -->
**Reorder List**: Collect the SKUs that are running low every Monday.

**Stock Check**: See whether a product is available before promising it to a customer.

**Shelf Count**: List what each shelf location should hold, to compare with a count by hand.
<!-- END MANUAL -->

---
