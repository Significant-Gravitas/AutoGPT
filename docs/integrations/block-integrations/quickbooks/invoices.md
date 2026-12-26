---
description: Blocks for creating, finding, reading and emailing a QuickBooks Online company's invoices.
layout:
  description:
    visible: false
---

# Quickbooks Invoices
<!-- MANUAL: file_description -->
Blocks for creating, finding, reading and emailing a QuickBooks Online company's invoices. Each block works on the QuickBooks company you connected through Intuit's sign-in; self-hosted AutoGPT needs an Intuit app's `QUICKBOOKS_CLIENT_ID` and `QUICKBOOKS_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Quick Books Create Invoice

### What it is
Create a QuickBooks Online invoice for a customer from product or service lines, in the customer's currency. It is recorded in the books but not emailed.

### How it works
<!-- MANUAL: how_it_works -->
Creates the invoice through QuickBooks' API, working out each line's amount as quantity times unit price, and does not email it. `lines` needs at least one entry, each an `item_id` from Find QuickBooks Products and Services and a `unit_price` of 0 or more, with an optional `quantity` above 0 (default 1) and `description`, e.g. `{"item_id": "5", "quantity": 2, "unit_price": 275.00}`. With multicurrency on, the invoice is booked in the customer's currency at QuickBooks' exchange rate for the day, and the block fails if QuickBooks has no rate for that day.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| customer_id | Who is billed (from Find QuickBooks Customers) | str | Yes |
| lines | What is billed: a product or service, quantity and price per line | List[QuickBooksInvoiceLineInput] | Yes |
| due_date | When payment is due; empty uses the customer's terms | str (date) | No |
| bill_email | Where Send QuickBooks Invoice will email it; empty keeps the customer's | str | No |
| invoice_number | Invoice number; empty lets QuickBooks number it, if the company allows | str | No |
| message | Message to the customer, printed on the invoice | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice_id | The new invoice's id, for Send QuickBooks Invoice | str |
| total | The invoice total, tax included, in the invoice's currency | float |
| invoice | The created invoice | QuickBooksInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**Invoice on Completion**: Bill a customer when a job is marked done in another tool.

**Monthly Services**: Invoice a fixed monthly service from a schedule.

**Accepted Quotes**: Turn an accepted quote's lines into an invoice for the same customer.
<!-- END MANUAL -->

---

## Quick Books Find Invoices

### What it is
Find QuickBooks Online invoices that are unpaid, overdue or paid, for one customer, by number or by due date.

### How it works
<!-- MANUAL: how_it_works -->
Runs a QuickBooks query on invoices, filtered by status, customer and due date and sorted by due date; an invoice number finds that one invoice whatever its status. With no `status` set it finds unpaid invoices, and it returns at most `limit` (100 by default, up to 1,000), so `total_balance`, converted to the company's home currency at each invoice's exchange rate, counts only the invoices returned.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| status | unpaid: something still owed; overdue: owed and past its due date (UTC); paid: a total above 0 with nothing left owing, which leaves out voided ones; any: all, voided included | "any" \| "unpaid" \| "overdue" \| "paid" | No |
| customer_id | Only this customer's invoices (from Find QuickBooks Customers) | str | No |
| invoice_number | Only the invoice with this number, e.g. '1037', whatever its status | str | No |
| due_from | Only invoices due on or after this date | str (date) | No |
| due_to | Only invoices due on or before this date | str (date) | No |
| limit | Most invoices to return, soonest due first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoices | Matching invoices, soonest due first | List[QuickBooksInvoice] |
| total_balance | What the returned invoices still have owing, in the company's home currency | float |

### Possible use case
<!-- MANUAL: use_case -->
**Overdue Follow-up**: List overdue invoices each morning and draft a reminder to each customer.

**Receivables Snapshot**: Report what customers still owe, in the home currency.

**Customer Statement**: List one customer's unpaid invoices to tell them what they owe.
<!-- END MANUAL -->

---

## Quick Books Get Invoice

### What it is
Get one QuickBooks Online invoice, with its lines and what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
Reads one invoice by its QuickBooks id, with its lines and its balance; QuickBooks' own subtotal line is left out.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| invoice_id | The invoice's id (from Find QuickBooks Invoices), not its number | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice | The invoice | QuickBooksInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**Customer Questions**: Read an invoice's lines to answer a customer asking what they were billed for.

**Balance Check**: See what is still owed on one invoice before chasing it.

**Line Review**: Check an invoice's lines and amounts before emailing it with Send QuickBooks Invoice.
<!-- END MANUAL -->

---

## Quick Books Send Invoice

### What it is
Email a QuickBooks Online invoice to the customer, with QuickBooks' link to view and pay it.

### How it works
<!-- MANUAL: how_it_works -->
Asks QuickBooks to email the invoice; an address given here is where it goes, and QuickBooks keeps it as the invoice's billing email. The request is made once and never retried, so a slow reply cannot send the invoice twice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| invoice_id | The invoice's id (from Create or Find QuickBooks Invoices) | str | Yes |
| send_to | Email address to send it to, which QuickBooks then keeps as the invoice's billing email; empty uses the billing email it has | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| email_status | EmailSent once QuickBooks has mailed it | str |
| invoice | The invoice as sent | QuickBooksInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**Create and Send**: Email an invoice as soon as Create QuickBooks Invoice makes it.

**Resend**: Send an invoice again to a new address the customer gives.

**Reminders**: Send an overdue invoice again from a reminder workflow.
<!-- END MANUAL -->

---
