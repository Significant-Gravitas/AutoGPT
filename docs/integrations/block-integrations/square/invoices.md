---
description: Blocks for finding, reading and sending a Square business's invoices.
layout:
  description:
    visible: false
---

# Square Invoices
<!-- MANUAL: file_description -->
Blocks for finding, reading and sending a Square business's invoices. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Square Find Invoices

### What it is
Find a Square location's invoices that are drafts, unpaid, overdue or paid, for everyone or one customer, with what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
Lists one location's invoices, most recently sent or drafted first, for everyone or one customer. A business with one active location never has to name it; with several, leaving `location` empty stops the block with a list of them to choose from. Square can't filter invoices by status, so for one the block reads up to 20 pages of 100 invoices in a run and keeps the matches; if `has_more` is true, run it again with `next_cursor`, within five minutes, to keep looking. `overdue` means something is owed on a due date that has passed in the invoice's own time zone. For an invoice with a deposit or instalments, `total`, `paid` and `owed` add them all up, and `due_date` is the next one still owed.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same, and use it within five minutes | str | No |
| status | unpaid: sent or scheduled, with something still owed; overdue: unpaid and past its due date | "any" \| "draft" \| "unpaid" \| "overdue" \| "paid" \| "canceled" | No |
| customer_id | Only this customer's invoices, from Find Square Customers | str | No |
| location | Location name or ID, from List Square Locations. Only needed when the business has more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| invoices | Matching invoices, most recently sent or drafted first | List[SquareInvoice] |

### Possible use case
<!-- MANUAL: use_case -->
**Chase Late Payers**: Find overdue invoices each Monday and draft a reminder for each.

**What Is Owed**: List everything one customer has not paid yet.

**Forgotten Drafts**: Find drafts that were never sent.
<!-- END MANUAL -->

---

## Square Get Invoice

### What it is
Get one Square invoice, with what it bills for, what is still owed and the link to pay it.

### How it works
<!-- MANUAL: how_it_works -->
Reads one invoice by its ID, then the order behind it for the lines it bills for, each with its quantity, unit price and total. `payment_url` is where the customer pays; Square's links expire after a while, and reading the invoice again gets a working one.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| invoice_id | The invoice's ID, from Find Square Invoices; not its number | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice | The invoice | SquareInvoice |
| lines | What it bills for | List[SquareInvoiceLine] |

### Possible use case
<!-- MANUAL: use_case -->
**Answer a Question**: Look up what an invoice was for when a customer asks.

**Fresh Link**: Get a working payment link to send again.

**Check Before Sending**: Read a draft's lines and total before publishing it.
<!-- END MANUAL -->

---

## Square Publish Invoice

### What it is
Publish a draft Square invoice. Square then sends it to the customer to pay, unless it was set up to be shared by hand. This can't be undone, and it never charges a card itself.

### How it works
<!-- MANUAL: how_it_works -->
Reads the draft, then publishes it as it stands at that moment. When someone looked it over first, pass the `version` they saw as `reviewed_version`: if the draft has been changed since, nothing is sent. Square emails it to the customer, or sends it later if the draft is scheduled. A draft set to `share_link` is not sent to anyone: `sent_by_square` is false, and `payment_url` is yours to send. An invoice that is not a draft is refused, so nothing is sent twice, and so is one set up to charge a saved card or bank account, which has to be published in Square. If Square does not answer, the request is repeated under the same idempotency key; if it never answers, the error says to check Square first.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| invoice_id | The invoice's ID, from Find Square Invoices; not its number | str | Yes |
| reviewed_version | The invoice's version when it was looked over, from Get or Create Square Invoice. If the draft has changed since, nothing is sent | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice | The invoice as published | SquareInvoice |
| status | UNPAID once it is out; SCHEDULED if it goes out later | str |
| sent_by_square | True when Square sends it to the customer. False when it was set up to be shared by hand: send them payment_url | bool |
| payment_url | Where the customer pays it | str |

### Possible use case
<!-- MANUAL: use_case -->
**Send After Approval**: Publish a draft once the owner has looked it over, passing the `version` they saw so that a later change is not sent unseen.

**Same-Day Billing**: Send the invoice as soon as a job is marked done.

**Text the Link**: Publish a share-by-link invoice and text the customer its link.
<!-- END MANUAL -->

---
