# Quickbooks Payments
<!-- MANUAL: file_description -->
_Add a description of this category of blocks._
<!-- END MANUAL -->

## Quick Books Find Payments

### What it is
Find payments QuickBooks Online received from customers, by customer or date, with the invoices each one paid.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| customer_id | Only this customer's payments (from Find QuickBooks Customers) | str | No |
| received_from | Only payments received on or after this date | str (date) | No |
| received_to | Only payments received on or before this date | str (date) | No |
| limit | Most payments to return, newest first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| payments | Matching payments, newest first, each with the invoices it paid | List[QuickBooksPayment] |
| total_received | What the returned payments came to, in the company's home currency | float |

### Possible use case
<!-- MANUAL: use_case -->
_Add practical use case examples here._
<!-- END MANUAL -->

---
