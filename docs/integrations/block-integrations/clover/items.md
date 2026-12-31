---
description: Look up prices and stock in Clover, and set stock counts.
layout:
  description:
    visible: false
---

# Clover Items
<!-- MANUAL: file_description -->
Look up what a Clover business sells, and keep its stock counts right.
<!-- END MANUAL -->

## Clover Find Items

### What it is
Find the items a Clover business sells, with price and how many are in stock, or only those running low. An item added or changed a moment ago may not show up yet.

### How it works
<!-- MANUAL: how_it_works -->
Lists items with their price, unit and stock, by part of a name, SKU or product code, or only those at or below the low-stock level set for each in Clover. An item whose price is typed in at the till has no price here, and one Clover keeps no count for has no stock. When exactly one item fits, its ID is in `item_id`.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same | str | No |
| search | Words in an item's name, SKU or product code; empty lists all | str | No |
| low_stock_only | Only items at or below the low-stock level set for them in Clover, which businesses in the US and Canada can set | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there may be more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| items | Matching items with price and stock; each size or color is an item of its own | List[CloverItem] |
| item_id | The ID when exactly one item matches | str |

### Possible use case
<!-- MANUAL: use_case -->
**Low Stock Alert**: Message the owner each morning with what is running out.

**Price List**: Copy items and prices into a spreadsheet or a website.
<!-- END MANUAL -->

---

## Clover Set Item Stock

### What it is
Set how many of a Clover item are in stock, replacing the count it had. The item's price, its low-stock level and whether it was switched off by hand stay as they are.

### How it works
<!-- MANUAL: how_it_works -->
Replaces the item's count with the one given; it doesn't add to it. The price, the low-stock level and whether the item was switched off by hand stay as they are. `confirmed` is false when Clover took the change without giving the new count back. The change is sent once: if Clover's reply is lost, the error says to check Clover before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| item_id | Item ID from Find Clover Items | str | Yes |
| stock | The new count, which replaces the old one; it is not added to it. E.g. 12, or 2.5 for something sold by the pound | float | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| item_id | ID of the item | str |
| item_name | Name of the item | str |
| stock | The count Clover now has; left out if Clover took the change without saying what the count is | float |
| confirmed | True when Clover said what the count now is. If false, look the item up again instead of setting it twice | bool |
| previous_stock | The count read before the change; left out when there was none. A sale in between is not in it | float |

### Possible use case
<!-- MANUAL: use_case -->
**After a Delivery**: Set new counts from a supplier's delivery note.

**Stocktake**: Copy a counted sheet into Clover.
<!-- END MANUAL -->

---
