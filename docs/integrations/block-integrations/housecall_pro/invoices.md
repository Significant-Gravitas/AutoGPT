---
description: List invoices in Housecall Pro and what is still owed.
layout:
  description:
    visible: false
---

# Housecall Pro Invoices
<!-- MANUAL: file_description -->
See the invoices in a Housecall Pro account and what customers still owe.
<!-- END MANUAL -->

## Housecall Pro List Invoices

### What it is
List Housecall Pro invoices by status, customer or date, most recently created first, with the total and what is still owed on each. For overdue ones, ask for open invoices due up to yesterday. Housecall Pro does not put the customer's name on an invoice here; the job ID says which job it bills.

### How it works
<!-- MANUAL: how_it_works -->
Lists invoices by status, customer or date, most recently created first, with the total and what is still owed on each. A part-paid invoice stays open, though it already has a payment date. An invoice doesn't carry the customer's name; its job ID says which job it bills. For overdue ones, ask for open invoices due up to yesterday. Days follow the company's own calendar. `has_more` with `next_page` gives the next page. It can't send, change or take payment for an invoice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run, for the next page. Keep the other inputs the same | int | No |
| status | Only these statuses, such as open for unpaid ones; empty for all | List["open" \| "pending_payment" \| "paid" \| "voided" \| "uncollectible" \| "canceled"] | No |
| customer_id | Only this customer's, by ID from Find Housecall Pro Customers | str | No |
| start_date | First day, on the company's calendar | str (date) | No |
| end_date | Last day, all of it included | str (date) | No |
| date_type | Which of the invoice's dates the first and last day are for. Part-paid invoices count as paid on the day of a payment | "created" \| "due" \| "paid" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total_count | How many match in all, counting the ones on other pages | int |
| has_more | True when there are more pages after this one | bool |
| next_page | Pass as page for the next page; left out on the last page | int |
| invoices | Invoices with number, status, dates, total and what is owed | List[HousecallProInvoice] |

### Possible use case
<!-- MANUAL: use_case -->
**Overdue List**: Send the office a list of overdue invoices every Monday.

**Payment Check**: See whether a customer has paid before booking their next visit.
<!-- END MANUAL -->

---
