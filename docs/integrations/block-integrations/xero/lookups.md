---
description: Blocks for finding the contacts, products and services, accounts and tax rates that other Xero blocks take by id or code.
layout:
  description:
    visible: false
---

# Xero Lookups
<!-- MANUAL: file_description -->
Blocks for finding the contacts, products and services, accounts and tax rates that other Xero blocks take by id or code. Each connection is one Xero organisation, picked at Xero's sign-in; connect again to add another. Self-hosted AutoGPT needs a Xero app's `XERO_CLIENT_ID` and `XERO_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A new Xero app starts on Xero's free Starter plan, which allows at most 5 connected organisations and 1,000 API calls per organisation a day.
<!-- END MANUAL -->

## Xero Find Accounts

### What it is
Find accounts in a Xero organisation's chart of accounts, with the code an invoice line is booked to and its default tax rate.

### How it works
<!-- MANUAL: how_it_works -->
Reads the organisation's active accounts of the kind chosen, revenue accounts by default, sorted by code. A `name` keeps those whose name or code contains it, whatever the case. There is no limit, so an empty name returns every active account of that kind. Each account comes with its type and the tax type its lines get by default.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| kind | revenue: where sales lines go; expense: where bill lines go; bank: where payments go; any: every active account | "any" \| "revenue" \| "expense" \| "bank" | No |
| name | Part of the account's name or code; empty lists them all | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| accounts | Matching active accounts, by code | List[XeroAccount] |

### Possible use case
<!-- MANUAL: use_case -->
**Invoice Coding**: Find the revenue account code to put on an invoice line.

**Expense Names**: Match the account codes on a bill's lines to their names.

**Chart Review**: List every active account to check the chart of accounts for duplicates.
<!-- END MANUAL -->

---

## Xero Find Contacts

### What it is
Find Xero contacts (customers and suppliers) by name or email, with the id the invoice, bill and payment blocks need and what each one owes or is owed.

### How it works
<!-- MANUAL: how_it_works -->
Asks Xero for contacts matching the search text, sorted by name, and returns at most `limit` (25 by default, up to 1,000), so an empty search lists the first `limit` contacts rather than all of them. An `email` must match the contact's whole address, whatever the case, and cannot contain a double quote or backslash; search, email and role all apply together. What each contact owes and is owed is in the organisation's base currency.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| search | Part of the contact's name, a person's name, its contact number or its email; empty lists them all | str | No |
| email | Only the contact whose email is exactly this | str | No |
| role | customer: has sales invoices; supplier: has bills; any: every active contact, new ones with neither included | "any" \| "customer" \| "supplier" | No |
| limit | Most contacts to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| contacts | Matching active contacts, by name | List[XeroContact] |
| has_more | True when the list is full, so there may be more contacts; raise limit or search for part of a name | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Who Emailed**: Find the customer behind an incoming email, to invoice them or see what they owe.

**Contact Lookup**: Get a customer's or supplier's id by name for the invoice, bill and payment blocks.

**Open Balances**: List customers with what each owes to decide whom to chase first.
<!-- END MANUAL -->

---

## Xero Find Items

### What it is
Find Xero products and services by name or code, with the code, price and account an invoice line needs.

### How it works
<!-- MANUAL: how_it_works -->
Reads the organisation's whole list of products and services, sorted by name, then keeps those whose name or code contains the text given, whatever the case. It returns at most `limit` (25 by default, up to 1,000), so an empty name lists the first `limit` items rather than all of them. Items you only buy are included too; `is_sold` shows which ones are for sale.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| name | Part of the item's name or code; empty lists them all | str | No |
| limit | Most products and services to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| items | Matching products and services, by name | List[XeroItem] |
| has_more | True when more of them match than limit let through | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Invoice Lines**: Find a product or service's code to put on an invoice line.

**Price Check**: Look up what a service is listed at before quoting it.

**Stock Check**: See the quantity on hand of an item Xero tracks as inventory.
<!-- END MANUAL -->

---

## Xero Find Tax Rates

### What it is
Find a Xero organisation's tax rates, with the tax type an invoice line names and the rate in percent.

### How it works
<!-- MANUAL: how_it_works -->
Reads the organisation's active tax rates, sorted by name, and keeps those that apply to sales (the default), to purchases, or all of them. Each comes with its `tax_type`, the code an invoice line takes, and its rate in percent. There is no name search or limit.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| use | sales: rates for invoice lines; purchases: rates for bill lines; any: every active rate | "any" \| "sales" \| "purchases" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tax_rates | Active tax rates | List[XeroTaxRate] |

### Possible use case
<!-- MANUAL: use_case -->
**Invoice Tax**: Find the tax type to put on an invoice line that should not use its account's default.

**Rate Check**: Confirm the sales tax percentage before quoting a price with tax included.

**Purchase Rates**: List the rates that apply to bills to check how a supplier's bill was taxed.
<!-- END MANUAL -->

---
