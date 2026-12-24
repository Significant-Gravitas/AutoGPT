---
description: Block for finding the products and services in a Square business's catalog, with prices.
layout:
  description:
    visible: false
---

# Square Items
<!-- MANUAL: file_description -->
Block for finding the products and services in a Square business's catalog, with prices. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Square Find Items

### What it is
Find the products and services in a Square catalog, with the price and ID of each variation, such as a size.

### How it works
<!-- MANUAL: how_it_works -->
Searches the names, descriptions and SKUs in the catalog, or lists all of it, leaving out archived items. Each item lists its variations, such as sizes, with a price and the ID Create Square Invoice takes. With a location, or when only one is active, it returns what that location sells at that location's prices. With several and none named, it returns the usual price and sets `price_differs_by_location` where some location has its own. The price is empty for a variation whose price is typed in at each sale, and `sold_by_measure` marks one priced by weight, length or time.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same, and use it within five minutes | str | No |
| search | Words in an item's name, description or SKU; empty lists all | str | No |
| location | Location name or ID, for what that location sells and its own prices. A business with one location can leave it out | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| items | Matching items by name, with a price for each variation | List[SquareItem] |

### Possible use case
<!-- MANUAL: use_case -->
**Price Questions**: Answer what a haircut costs from the live price list.

**Build an Invoice**: Find the variation ID of a saved service to bill for.

**Price Check**: List every item to compare with a supplier's new prices.
<!-- END MANUAL -->

---
