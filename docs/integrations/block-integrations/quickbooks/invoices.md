# Quickbooks Invoices
<!-- MANUAL: file_description -->
_Add a description of this category of blocks._
<!-- END MANUAL -->

## Quick Books Create Invoice

### What it is
Create a QuickBooks Online invoice for a customer from product or service lines, in the customer's currency. It is recorded in the books but not emailed.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---

## Quick Books Find Invoices

### What it is
Find QuickBooks Online invoices that are unpaid, overdue or paid, for one customer, by number or by due date.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---

## Quick Books Get Invoice

### What it is
Get one QuickBooks Online invoice, with its lines and what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---

## Quick Books Send Invoice

### What it is
Email a QuickBooks Online invoice to the customer, with QuickBooks' link to view and pay it.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---
