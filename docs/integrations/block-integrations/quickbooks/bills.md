# Quickbooks Bills
<!-- MANUAL: file_description -->
_Add a description of this category of blocks._
<!-- END MANUAL -->

## Quick Books Find Bills

### What it is
Find QuickBooks Online bills from suppliers that are unpaid, overdue or paid, for one vendor, by number or by due date.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| status | unpaid: something still owed; overdue: owed and past its due date (UTC); paid: a total above 0 with nothing left owing, which leaves out voided ones; any: all, voided included | "any" \| "unpaid" \| "overdue" \| "paid" | No |
| vendor_id | Only this vendor's bills (from Find QuickBooks Vendors) | str | No |
| bill_number | Only the bill with this number, as the vendor wrote it, whatever its status | str | No |
| due_from | Only bills due on or after this date | str (date) | No |
| due_to | Only bills due on or before this date | str (date) | No |
| limit | Most bills to return, soonest due first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| bills | Matching bills, soonest due first | List[QuickBooksBill] |
| total_balance | What the returned bills still have owing, in the company's home currency | float |

### Possible use case
<!-- MANUAL: use_case -->
_Add practical use case examples here._
<!-- END MANUAL -->

---

## Quick Books Get Bill

### What it is
Get one QuickBooks Online bill, with its lines, expense accounts and what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
_Add technical explanation here._
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| bill_id | The bill's id (from Find QuickBooks Bills), not its number | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| bill | The bill | QuickBooksBill |

### Possible use case
<!-- MANUAL: use_case -->
_Add practical use case examples here._
<!-- END MANUAL -->

---
