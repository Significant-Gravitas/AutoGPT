---
description: Block for finding the payments a Square location took, with tips, fees and refunds.
layout:
  description:
    visible: false
---

# Square Payments
<!-- MANUAL: file_description -->
Block for finding the payments a Square location took, with tips, fees and refunds. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A business with one active location never has to name it; with several, leaving `location` empty stops the block with a list of them to choose from.
<!-- END MANUAL -->

## Square Find Payments

### What it is
Find payments a Square location took, by date, status or customer, with the tip, fees and refunds of each.

### How it works
<!-- MANUAL: how_it_works -->
Lists one location's payments, newest first, by the day they were taken in that location's own time zone. An end date alone covers the year up to it, and no dates at all cover the last year. Square can't filter payments by status or customer, so for those the block reads up to 20 pages of 100 payments in a run and keeps the matches; if `has_more` is true, run it again with `next_cursor`, within five minutes, to keep looking. `amount` includes tax but not the tip. `fees` adds Square's processing fees, including later adjustments, and any fee another app took; Square adds its fee some time after the payment, so it can be 0 at first. `refunded` is what has been given back so far; a refunded payment's status stays COMPLETED. A payment is only linked to a customer when Square knows who paid.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same, and use it within five minutes | str | No |
| start_date | First day to include, in the location's time zone. Left out, it looks back one year | str (date) | No |
| end_date | Last day to include. Left out, it looks up to now | str (date) | No |
| status | completed: the money was taken, even if refunded since; approved: held on the card but not taken yet | "any" \| "completed" \| "approved" \| "pending" \| "canceled" \| "failed" | No |
| customer_id | Only this customer's payments, from Find Square Customers | str | No |
| location | Location name or ID, from List Square Locations. Only needed when the business has more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| payments | Payments, newest first, with tip, fees and refunds | List[SquarePayment] |

### Possible use case
<!-- MANUAL: use_case -->
**Did They Pay**: Check whether a customer's payment went through before chasing them.

**Tip Report**: List a week's payments with the tip on each.

**Refund Check**: See which of yesterday's payments were refunded, and by how much.
<!-- END MANUAL -->

---
