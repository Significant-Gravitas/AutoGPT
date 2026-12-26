---
description: Blocks for reading the payments a Xero organisation has received from customers or made to suppliers.
layout:
  description:
    visible: false
---

# Xero Payments
<!-- MANUAL: file_description -->
Blocks for reading the payments a Xero organisation has received from customers or made to suppliers. Each connection is one Xero organisation, picked at Xero's sign-in; connect again to add another. Self-hosted AutoGPT needs a Xero app's `XERO_CLIENT_ID` and `XERO_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A new Xero app starts on Xero's free Starter plan, which allows at most 5 connected organisations and 1,000 API calls per organisation a day.
<!-- END MANUAL -->

## Xero Find Payments

### What it is
Find payments a Xero organisation received from customers against invoices or paid to suppliers against bills, by contact or date, with the invoice or bill each one paid. Refunds, prepayments and overpayments are not included.

### How it works
<!-- MANUAL: how_it_works -->
Asks Xero for payments in one direction, received from customers by default, filtered by contact and date and sorted newest first. Deleted payments are left out, and each payment names the one invoice or bill it paid. It returns at most `limit` (100 by default, up to 1,000), so `total` counts only the payments returned. Each amount is in its invoice's or bill's currency, while `total` is converted to the organisation's base currency at each payment's exchange rate.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| direction | received: from customers against invoices; paid: to suppliers against bills | "received" \| "paid" | No |
| contact_id | Only this contact's payments (from Find Xero Contacts) | str | No |
| paid_from | Only payments made on or after this date | str (date) | No |
| paid_to | Only payments made on or before this date | str (date) | No |
| limit | Most payments to return, newest first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| payments | Matching payments, newest first, each with the invoice or bill it paid | List[XeroPayment] |
| total | What the returned payments came to, in the organisation's base currency | float |
| has_more | True when the list is full, so there may be more payments and total covers only these; raise limit or narrow the dates | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Month-End Reconciliation**: List last month's payments and the invoice each one paid, narrowing the dates if more than `limit` payments match.

**Payment Received**: Confirm a customer's payment is recorded before shipping their order.

**Supplier Payments**: List what was paid to one supplier this quarter, and against which bills.
<!-- END MANUAL -->

---
