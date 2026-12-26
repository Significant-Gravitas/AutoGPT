---
description: Block for adding up a Square location's sales over a day or a range of days.
layout:
  description:
    visible: false
---

# Square Sales
<!-- MANUAL: file_description -->
Block for adding up a Square location's sales over a day or a range of days. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A business with one active location never has to name it; with several, leaving `location` empty stops the block with a list of them to choose from.
<!-- END MANUAL -->

## Square Sales Summary

### What it is
Add up a Square location's sales for a day or a range of days: gross, tips, refunds, fees, net and number of payments, in the location's own time zone and currency.

### How it works
<!-- MANUAL: how_it_works -->
Reads every payment and refund at one location for the days given, in that location's time zone, and adds them up in its currency. `gross` counts completed payments before tips, with tax included and discounts already off, so it is not the figure Square's own reports call gross sales. `refunds` counts refunds made on those days, whatever day the payment was, and includes ones still being processed. `net` is gross plus tips, less refunds and fees. Square adds its fee to a payment some time after taking it: `missing_fee_count` says how many payments have none yet, and while it is above 0 the net will still fall. A day still under way is added up to now, and cash counts. Payments count on the day they were created, so one taken offline counts when Square received it. It reads up to 100 pages of payments and as many of refunds, normally 100 to a page; past that it stops with an error rather than give a partial total, so use fewer days.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| start_date | First day to include, in the location's time zone | str (date) | Yes |
| end_date | Last day to include. Left out, it covers the first day only | str (date) | No |
| location | Location name or ID, from List Square Locations. Only needed when the business has more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| gross | Taken from customers before tips, with tax included and discounts already off | str |
| tips | Tips on those payments | str |
| refunds | Refunds made on these days, including of earlier payments | str |
| fees | Processing and app fees, less any that refunds returned | str |
| net | Gross plus tips, less refunds and fees | str |
| payment_count | Completed payments | int |
| refund_count | Refunds made on these days | int |
| missing_fee_count | Payments Square has not reported a fee for yet. Above 0, fees will still rise and net will fall; run it again later | int |
| currency | The location's currency | str |
| time_zone | The time zone the days are in | str |
| location_name | The location added up | str |

### Possible use case
<!-- MANUAL: use_case -->
**End of Day**: Send the owner yesterday's takings each morning.

**Weekly Comparison**: Compare this week's net with last week's.

**Shop by Shop**: Add up each location separately and put them side by side.
<!-- END MANUAL -->

---
