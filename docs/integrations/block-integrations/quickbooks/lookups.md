---
description: Blocks for finding the customers, vendors and products or services that other QuickBooks blocks take by id.
layout:
  description:
    visible: false
---

# Quickbooks Lookups
<!-- MANUAL: file_description -->
Blocks for finding the customers, vendors and products or services that other QuickBooks blocks take by id. Each block works on the QuickBooks company you connected through Intuit's sign-in; self-hosted AutoGPT needs an Intuit app's `QUICKBOOKS_CLIENT_ID` and `QUICKBOOKS_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Quick Books Find Customers

### What it is
Find QuickBooks Online customers by name or email, with the id the invoice and payment blocks need and what each one owes.

### How it works
<!-- MANUAL: how_it_works -->
Searches customers whose display name contains the text given, sorted by name, and returns at most `limit` (25 by default, up to 1,000), so an empty name lists the first `limit` customers rather than all of them. An email is matched exactly against each customer's addresses, among the first 1,000 customers the name search finds. A name containing `%` is refused, and `_` matches any one character, as QuickBooks reads both as wildcards.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| name | Part of the customer's display name; empty lists them all | str | No |
| email | Only the customer whose email is exactly this; one with several addresses matches any of them | str | No |
| limit | Most customers to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| customers | Matching customers, by name | List[QuickBooksCustomer] |

### Possible use case
<!-- MANUAL: use_case -->
**Who Emailed**: Find the customer behind an incoming email, to invoice them or see what they owe.

**Customer Lookup**: Get a customer's id by name for the invoice and payment blocks.

**Open Balances**: List customers with what each owes to decide whom to chase first.
<!-- END MANUAL -->

---

## Quick Books Find Items

### What it is
Find QuickBooks Online products and services by name, with the id and price an invoice line needs.

### How it works
<!-- MANUAL: how_it_works -->
Searches products and services whose name contains the text given, sorted by name, keeping only inventory, non-inventory and service items, the kinds an invoice line can bill. It returns at most `limit` (25 by default, up to 1,000), so an empty name lists the first `limit` items rather than all of them. A name containing `%` is refused, and `_` matches any one character, as QuickBooks reads both as wildcards.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| name | Part of the product or service name; empty lists them all | str | No |
| limit | Most products and services to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| items | Matching products and services, by name | List[QuickBooksItem] |

### Possible use case
<!-- MANUAL: use_case -->
**Invoice Lines**: Find a product or service's id and price to put on an invoice line.

**Price Check**: Look up what a service is listed at before quoting it.

**Quote Building**: Look up several services by name to assemble the lines of a quote.
<!-- END MANUAL -->

---

## Quick Books Find Vendors

### What it is
Find QuickBooks Online vendors (suppliers) by name or email, with the id Find QuickBooks Bills needs and what is owed to each.

### How it works
<!-- MANUAL: how_it_works -->
Searches vendors whose display name contains the text given, sorted by name, and returns at most `limit` (25 by default, up to 1,000), so an empty name lists the first `limit` vendors rather than all of them. An email is matched exactly against each vendor's addresses, among the first 1,000 vendors the name search finds. A name containing `%` is refused, and `_` matches any one character, as QuickBooks reads both as wildcards.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| name | Part of the vendor's display name; empty lists them all | str | No |
| email | Only the vendor whose email is exactly this; one with several addresses matches any of them | str | No |
| limit | Most vendors to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| vendors | Matching vendors, by name | List[QuickBooksVendor] |

### Possible use case
<!-- MANUAL: use_case -->
**Supplier Bills**: Get a vendor's id to list their bills with Find QuickBooks Bills.

**Supplier Balance**: See what is still owed to a supplier.

**Supplier Contact**: Find a supplier's email by name to send them a remittance note.
<!-- END MANUAL -->

---
