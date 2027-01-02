---
description: Blocks for creating, finding, reading and emailing a Xero organisation's sales invoices.
layout:
  description:
    visible: false
---

# Xero Invoices
<!-- MANUAL: file_description -->
Blocks for creating, finding, reading and emailing a Xero organisation's sales invoices. Each connection is one Xero organisation, picked at Xero's sign-in; connect again to add another. Self-hosted AutoGPT needs a Xero app's `XERO_CLIENT_ID` and `XERO_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A new Xero app starts on Xero's free Starter plan, which allows at most 5 connected organisations and 1,000 API calls per organisation a day.
<!-- END MANUAL -->

## Xero Create Invoice

### What it is
Create a Xero sales invoice for a customer, in the customer's currency, as a draft or approved. It is recorded but not emailed.

### How it works
<!-- MANUAL: how_it_works -->
Creates the invoice through Xero's API as a draft, or as approved when `approve` is on, and does not email it. `lines` needs at least one entry, each with a `description` or an `item_code`, a `quantity` above 0 (default 1) and a `unit_price` of 0 or more, e.g. `{"description": "Site visit", "quantity": 2, "unit_price": 275.00, "account_code": "200"}`; quantities and prices are rounded to four decimal places. An item code lets Xero fill in the price, account and description a line leaves out. The invoice is in the contact's default currency, or the organisation's base currency if the contact has none, at Xero's exchange rate. A lost reply is retried with the same key so Xero does not create the invoice twice, and if the outcome is still unknown the error says to check Find Xero Invoices first; running the block again creates another invoice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| contact_id | Who is billed (from Find Xero Contacts) | str | Yes |
| lines | What is billed: a description or item, quantity and price per line | List[XeroInvoiceLineInput] | Yes |
| approve | Approve the invoice, so it is in the books and can be emailed. Off leaves a draft someone can review and approve in Xero. | bool | No |
| due_date | When payment is due, needed to approve the invoice; Xero does not fill it in from payment terms | str (date) | No |
| invoice_date | The date on the invoice; empty is today in the organisation's time zone | str (date) | No |
| invoice_number | Invoice number; empty lets Xero number it | str | No |
| reference | Reference shown on the invoice, e.g. a purchase order number | str | No |
| prices_include_tax | Whether the line prices already include tax | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice_id | The new invoice's id, for Send Xero Invoice | str |
| invoice_number | The invoice's number | str |
| total | The invoice total, tax included, in the invoice's currency | float |
| invoice | The created invoice | XeroInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**Invoice on Completion**: Draft an invoice when a job is marked done in another tool, for someone to approve in Xero.

**Monthly Services**: Create an approved invoice for a fixed monthly service from a scheduled workflow.

**Accepted Quotes**: Turn an accepted quote's lines into an invoice for the same customer.
<!-- END MANUAL -->

---

## Xero Find Invoices

### What it is
Find Xero sales invoices that are unpaid, overdue, paid or still drafts, for one customer, by number or by due date.

### How it works
<!-- MANUAL: how_it_works -->
Asks Xero for sales invoices filtered by status, customer and due date, soonest due first. With no `status` set it finds unpaid invoices. For `overdue` it first asks Xero for the organisation's time zone, and fails if that lookup fails, because it can't tell what day it is there. An invoice number replaces the status filter but still combines with the customer and dates; one containing a comma is refused. It returns at most `limit` (100 by default, up to 1,000), so `total_due`, converted to the organisation's base currency at each invoice's exchange rate, counts only the invoices returned, including any drafts among them.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| status | unpaid: approved and still owed; overdue: owed and past its due date where the organisation is; paid: paid in full; draft: not approved yet (draft or awaiting approval), so not in the books; any: every status, voided and deleted included | "any" \| "unpaid" \| "overdue" \| "paid" \| "draft" | No |
| contact_id | Only this customer's invoices (from Find Xero Contacts) | str | No |
| invoice_number | Only the invoice with this number, e.g. 'INV-0042', whatever its status | str | No |
| due_from | Only invoices due on or after this date | str (date) | No |
| due_to | Only invoices due on or before this date | str (date) | No |
| limit | Most invoices to return, soonest due first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoices | Matching sales invoices with their lines, soonest due first | List[XeroInvoice] |
| total_due | What the returned invoices still have owing, in the organisation's base currency | float |
| has_more | True when the list is full, so there may be more invoices and total_due covers only these; raise limit or narrow the dates | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Overdue Follow-up**: List overdue invoices each morning and have Otto draft a reminder to each customer.

**Receivables Snapshot**: Report what customers still owe, in the organisation's base currency.

**Customer Statement**: List one customer's unpaid invoices to tell them what they owe.
<!-- END MANUAL -->

---

## Xero Get Invoice

### What it is
Get one Xero sales invoice, with its lines, tax and what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
Reads one sales invoice by its Xero id, with its lines, tax, what has been paid and what is still owed, in the invoice's own currency. The id must be Xero's own, such as `243216c5-369e-4056-ac67-05388f86dc81`, not the invoice number; anything else is refused before Xero is called, and the id of a bill gives an error.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| invoice_id | The invoice's id (from Find Xero Invoices), not its number | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice | The invoice | XeroInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**Customer Questions**: Read an invoice's lines to answer a customer asking what they were billed for.

**Balance Check**: See what is still owed on one invoice before chasing it.

**Line Review**: Check an invoice's lines and tax before emailing it with Send Xero Invoice.
<!-- END MANUAL -->

---

## Xero Send Invoice

### What it is
Email a Xero sales invoice to the customer's email address and to the contact people set to receive invoices, using the organisation's invoice email template.

### How it works
<!-- MANUAL: how_it_works -->
Asks Xero to email the invoice; Xero chooses the recipients and wording, and the block takes no address or message of its own. The block does not check the invoice's status first, so a draft fails with Xero's error. Xero also caps invoice emails: 1,000 a day on a paid subscription, 20 on a trial and none for the demo company. A lost reply is retried with the same key, only while Xero still remembers it, so Xero does not send the email twice; if the outcome is still unknown the error says to check the invoice's history in Xero. Running the block again sends another email. If the email went out but the invoice can't be read back, the block still succeeds with `sent` and leaves `invoice` out.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| invoice_id | The invoice's id (from Create or Find Xero Invoices); it must be approved or awaiting approval, not a draft | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| sent | True once Xero has emailed it | bool |
| invoice | The invoice as sent; left out if Xero sent it but could not be read again | XeroInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**Create and Send**: Email an invoice as soon as Create Xero Invoice makes it with `approve` on.

**Send After Approval**: Email an invoice once someone has approved its draft in Xero.

**Reminders**: Send an overdue invoice again from a reminder workflow.
<!-- END MANUAL -->

---
