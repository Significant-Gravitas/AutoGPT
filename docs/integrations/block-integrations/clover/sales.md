---
description: Add up a Clover business's sales, tax, tips and refunds.
layout:
  description:
    visible: false
---

# Clover Sales
<!-- MANUAL: file_description -->
Add up what a Clover business took.
<!-- END MANUAL -->

## Clover Sales Summary

### What it is
Add up a Clover business's sales for a day or a range of days: payments taken, tax, tips, refunds and net, in its own time zone and currency. Unpaid orders and cancelled payments don't count. A payment counts on the day Clover's servers got it, so one taken offline can count on a later day.

### How it works
<!-- MANUAL: how_it_works -->
Adds up every payment and refund on the days given, up to a year, in the business's own time zone. Only payments Clover shows as successful count; held or pending ones are in `unfinished_count`. A refund counts as soon as it is made, pending ones included. Net is gross plus tips, less refunds: the figure Clover's own reports call Amount Collected. Clover lists manual refunds only with their orders, so one added to an order from before these days is not in the total. Clover's processing fees aren't in its API, so net does not take them off. It reads up to 300 pages of 1,000 records in all. If any part can't be read in full, the block stops with an error instead of giving a partial total.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| start_date | First day to include, in the business's time zone | str (date) | Yes |
| end_date | Last day to include, at most a year in all. Left out, it covers the first day only | str (date) | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| gross | Payments taken, before tips, with tax and service charges in them and discounts already off | str |
| tax | The part of gross that is tax | str |
| tips | Tips on those payments | str |
| refunds | Refunds made on these days, including of earlier payments, with their tax and tips. Pending ones count too | str |
| manual_refunds | Money given back on these days without refunding a payment, on orders made on these days | str |
| net | Gross plus tips, less both kinds of refund, which Clover's reports call Amount Collected; their Net Sales leaves tips out. Clover's processing fees are not taken off | str |
| payment_count | Payments taken | int |
| refund_count | Refunds of both kinds | int |
| unfinished_count | Payments left out because they are held, pending or being cancelled. Above 0, the totals may still change | int |
| currency | The business's currency | str |
| time_zone | The time zone the days are in | str |

### Possible use case
<!-- MANUAL: use_case -->
**End of Day**: Send the owner yesterday's sales, tips and refunds.

**Month by Month**: Compare this month with the last one.

**Tax Set Aside**: Work out how much of the week's takings is tax.
<!-- END MANUAL -->

---
