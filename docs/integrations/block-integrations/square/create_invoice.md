---
description: Block for drafting a Square invoice from saved items or your own lines.
layout:
  description:
    visible: false
---

# Square Create Invoice
<!-- MANUAL: file_description -->
Block for drafting a Square invoice from saved items or your own lines. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. Square's invoices work in Australia, Canada, France, Ireland, Japan, Spain, the United Kingdom and the United States. A business with one active location never has to name it; with several, leaving `location` empty stops the block with a list of them to choose from.
<!-- END MANUAL -->

## Square Create Invoice

### What it is
Draft a Square invoice for a customer from saved items or your own lines. It is not sent until it is published.

### How it works
<!-- MANUAL: how_it_works -->
Square keeps what an invoice bills for as an order, so the block makes an order and then a draft invoice for it, with one payment due on `due_date`. A line is either a saved item, by its variation ID and at its saved price unless you give one, or your own name and price. Square adds no tax by itself; `tax_percent` is added on top of every line. Before anything is made, it checks that the location is open, the due date has not passed there, the prices fit the currency and the customer exists, with an email address if Square is to email them. If Square then refuses the invoice, for example because a payment method does not work in that country, the order is left open and unpaid in Square and the error gives its ID. Each request is repeated under the same idempotency key if Square does not answer, so a lost reply does not make two; if it never answers, the error says to check Square first. Nothing reaches the customer until the draft is published.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| customer_id | Who is billed, from Find or Create Square Customer | str | Yes |
| lines | What is billed | List[SquareInvoiceLineInput] | Yes |
| due_date | When payment is due | str (date) | Yes |
| title | Title of the invoice, e.g. 'Kitchen repaint' | str | No |
| message | Message to the customer, printed on the invoice | str | No |
| tax_percent | Tax added to every line, e.g. 8.25. Square adds none by itself, even for items that are taxed at the till | float | No |
| delivery | What publishing does. email: Square emails the customer; share_link: Square only makes a payment link for you to send | "email" \| "share_link" | No |
| payment_methods | How the customer may pay online; some work only in some countries | List["card" \| "bank_account" \| "square_gift_card" \| "cash_app_pay" \| "buy_now_pay_later"] | No |
| location | Location name or ID, from List Square Locations. Only needed when the business has more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| invoice_id | The draft's ID, for Publish Square Invoice | str |
| total | The invoice total, tax included | str |
| currency | The location's currency | str |
| invoice | The draft invoice | SquareInvoice |

### Possible use case
<!-- MANUAL: use_case -->
**After the Job**: Draft an invoice from the hours and materials noted for a finished job.

**Regular Clients**: Draft the same monthly invoice for each client, ready to look over.

**From a Quote**: Turn an accepted quote's lines into a draft invoice.
<!-- END MANUAL -->

---
