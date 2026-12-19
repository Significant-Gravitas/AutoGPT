# Quickbooks Lookups
<!-- MANUAL: file_description -->
_Add a description of this category of blocks._
<!-- END MANUAL -->

## Quick Books Find Customers

### What it is
Find QuickBooks Online customers by name or email, with the id the invoice and payment blocks need and what each one owes.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---

## Quick Books Find Items

### What it is
Find QuickBooks Online products and services by name, with the id and price an invoice line needs.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---

## Quick Books Find Vendors

### What it is
Find QuickBooks Online vendors (suppliers) by name or email, with the id Find QuickBooks Bills needs and what is owed to each.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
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
_Add practical use case examples here._
<!-- END MANUAL -->

---
