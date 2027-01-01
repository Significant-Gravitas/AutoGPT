---
description: Buy a shipping label in ShipStation within a price limit.
layout:
  description:
    visible: false
---

# ShipStation Buy Label
<!-- MANUAL: file_description -->
Buy the label for a shipment in ShipStation. This spends the account's money. The ShipStation blocks need a V2 API key, which the account owner makes under Settings > Account > API Settings on a Standard or Premium plan.
<!-- END MANUAL -->

## ShipStation Buy Label

### What it is
Buy the shipping label for a shipment in ShipStation. Spends the account's money. It checks the price first and buys nothing above your maximum, or if the shipment already has a label. The carrier can still bill more later if the parcel is bigger or heavier than ShipStation says.

### How it works
<!-- MANUAL: how_it_works -->
Checks first that the shipment has no label in use, then asks ShipStation for today's price. Shipping, insurance, surcharges, duties and taxes all count. If that is over `max_price`, or in another currency, nothing is bought. Otherwise it buys at the price it just checked, once.

Only one run at a time can buy for a shipment. If ShipStation's reply is lost, the error says where to look, and the shipment stays blocked for half an hour so that nobody buys it again by mistake. After a purchase it stays blocked for two minutes, so to replace a label you just voided, wait that long before buying again. The carrier can bill more later if the parcel is bigger or heavier than ShipStation says.

A key that starts with `TEST_` makes sandbox labels: `is_test` is true, nothing is paid, and the label can't be used.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| shipment_id | The shipment to send, from List ShipStation Shipments | str | Yes |
| carrier_id | From Compare ShipStation Rates | str | Yes |
| service_code | From Compare ShipStation Rates, e.g. ups_ground | str | Yes |
| max_price | The most to pay, insurance, surcharges, duties and taxes included. If the label costs more, nothing is bought | float | Yes |
| currency | What max_price is in, e.g. USD or GBP | str | No |
| package_type | From Compare ShipStation Rates, e.g. medium_flat_rate_box. Needed only when the service has a price for several | str | No |
| label_size | 4x6 inches for a label printer, or a letter page | "4x6" \| "letter" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| label_id | For Track Package and Void Label | str |
| tracking_number | The carrier's tracking number | str |
| label_url | PDF to print, for 90 days. Anyone with the link can open it | str |
| price_paid | What the label cost, shipping and insurance together; empty if not given. Duties and taxes, which max_price covers too, are not in it | str |
| currency | What price_paid is in | str |
| is_test | True for a sandbox label: nothing was paid, and it can't be used | bool |
| warnings | What to check before handing the parcel over | List[str] |
| label | The whole label | ShipStationLabel |

### Possible use case
<!-- MANUAL: use_case -->
**Approve and Ship**: Compare rates, let a person approve one, then buy it and send the label to the printer.

**Small Orders**: Buy the chosen service by itself for parcels under a set price.
<!-- END MANUAL -->

---
