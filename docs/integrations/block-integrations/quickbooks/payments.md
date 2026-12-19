---
description: Blocks for reading the payments a QuickBooks Online company has received from its customers.
layout:
  description:
    visible: false
---

# Quickbooks Payments
<!-- MANUAL: file_description -->
Blocks for reading the payments a QuickBooks Online company has received from its customers. Each block works on the QuickBooks company you connected through Intuit's sign-in; self-hosted AutoGPT needs an Intuit app's `QUICKBOOKS_CLIENT_ID` and `QUICKBOOKS_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Quick Books Find Payments

### What it is
Find payments QuickBooks Online received from customers, by customer or date, with the invoices each one paid.

### How it works
<!-- MANUAL: how_it_works -->
Runs a QuickBooks query on payments, filtered by customer and date received and sorted newest first; each payment lists the invoices it paid. The total is converted to the company's home currency at each payment's exchange rate.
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
**Month-End Reconciliation**: List last month's payments and the invoices each one settled.

**Payment Received**: Confirm a customer's payment arrived before shipping their order.
<!-- END MANUAL -->

---
