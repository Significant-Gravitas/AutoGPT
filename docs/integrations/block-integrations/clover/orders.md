---
description: Find a Clover business's orders, with payments, tips and refunds.
layout:
  description:
    visible: false
---

# Clover Orders
<!-- MANUAL: file_description -->
Find the orders a Clover business took.
<!-- END MANUAL -->

## Clover Find Orders

### What it is
Find a Clover business's orders for a day or a range of days, with line items, payments, tips, refunds and totals. An order is on the day Clover's servers got it, so one made while a register was offline can show up on a later day.

### How it works
<!-- MANUAL: how_it_works -->
Returns the orders made on the days given, up to 89 at a time, in the business's own time zone. Each has its lines, payments, tips, refunds and total. Only money Clover shows as taken counts as paid. Clover cuts very long orders short; those have `incomplete` set. When `has_more` is true, run it again with `next_cursor` as `cursor` and the other inputs the same.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same | str | No |
| start_date | First day to include, in the business's time zone | str (date) | Yes |
| end_date | Last day to include, at most 89 days in all. Left out, it covers the first day only | str (date) | No |
| payment_status | open: nothing paid yet; credited: money was given back without refunding a payment | "any" \| "open" \| "paid" \| "partially_paid" \| "refunded" \| "partially_refunded" \| "credited" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there may be more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| orders | Orders, newest first, with their lines, payments and totals | List[CloverOrder] |

### Possible use case
<!-- MANUAL: use_case -->
**Daily Export**: Copy yesterday's orders into a spreadsheet.

**Unpaid Orders**: List orders still open at the end of the day.

**Refund Check**: Go over this week's refunded orders.
<!-- END MANUAL -->

---
