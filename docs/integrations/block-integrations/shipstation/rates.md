---
description: Compare what carriers charge for a parcel.
layout:
  description:
    visible: false
---

# ShipStation Rates
<!-- MANUAL: file_description -->
Compare what the carriers connected to ShipStation would charge.
<!-- END MANUAL -->

## Ship Station Compare Rates

### What it is
Compare what carriers charge for a shipment in ShipStation, by its saved address, weight and size. Buys nothing.

### How it works
<!-- MANUAL: how_it_works -->
Gets each connected carrier's price for a shipment that is in ShipStation, cheapest first, with the service and delivery time. Nothing is bought or saved. The carrier ID and service code go into Buy ShipStation Label.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| shipment_id | From List ShipStation Shipments, e.g. se-2102034 | str | Yes |
| carrier_ids | Carrier IDs to ask, e.g. se-123890. Empty asks every carrier | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| rates | Cheapest first, within each currency | List[ShipStationRate] |
| problems | Carriers or services that gave no price, and why | List[str] |
| is_test | True with a sandbox key, whose prices may be made up | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Cheapest in Time**: Pick the cheapest service that arrives by a date.

**Before Buying**: Show a person the options to choose from.
<!-- END MANUAL -->

---

## Ship Station Estimate Rates

### What it is
Estimate what carriers charge to send a parcel today, from its weight, size and postal codes. An estimate leaves out insurance and may leave out surcharges.

### How it works
<!-- MANUAL: how_it_works -->
Gets prices for a parcel you describe by weight, size and postal codes, without a shipment in ShipStation. An estimate leaves out insurance and may leave out surcharges. Nothing is bought or saved, and a label can't be bought from an estimate.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| from_city | E.g. Austin | str | Yes |
| from_state | State or province, e.g. TX | str | Yes |
| from_postal_code | E.g. 78756 | str | Yes |
| to_city | E.g. San Jose | str | Yes |
| to_state | State or province, e.g. CA | str | Yes |
| to_postal_code | E.g. 95128 | str | Yes |
| weight | Weight, packaging included | float | Yes |
| weight_unit | What the weight is in | "ounce" \| "pound" \| "gram" \| "kilogram" | No |
| length | Box length. Give all three sides, or prices can be too low | float | No |
| width | Box width | float | No |
| height | Box height | float | No |
| size_unit | What the box sides are in | "inch" \| "centimeter" | No |
| from_country | Two-letter country code | str | No |
| to_country | Two-letter country code | str | No |
| to_home | Whether it goes to a home; some carriers charge more | "unknown" \| "yes" \| "no" | No |
| carrier_ids | Carrier IDs to ask, e.g. se-123890. Empty asks every carrier | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| rates | Cheapest first, within each currency | List[ShipStationRate] |
| problems | Carriers or services that gave no price, and why | List[str] |
| is_test | True with a sandbox key, whose prices may be made up | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Shipping Quote**: Tell a customer what sending their order would cost.

**Box Size**: Compare the price of two boxes for the same item.
<!-- END MANUAL -->

---
