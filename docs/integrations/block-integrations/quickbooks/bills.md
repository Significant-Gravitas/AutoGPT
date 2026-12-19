---
description: Blocks for reading the bills a QuickBooks Online company owes its suppliers.
layout:
  description:
    visible: false
---

# Quickbooks Bills
<!-- MANUAL: file_description -->
Blocks for reading the bills a QuickBooks Online company owes its suppliers. Each block works on the QuickBooks company you connected through Intuit's sign-in; self-hosted AutoGPT needs an Intuit app's `QUICKBOOKS_CLIENT_ID` and `QUICKBOOKS_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Quick Books Find Bills

### What it is
Find QuickBooks Online bills from suppliers that are unpaid, overdue or paid, for one vendor, by number or by due date.

### How it works
<!-- MANUAL: how_it_works -->
Runs a QuickBooks query on bills, filtered by status, vendor and due date and sorted by due date; a bill number finds that one bill whatever its status. The total owed is converted to the company's home currency at each bill's exchange rate.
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
**Bills Due Soon**: List the unpaid bills due in the next seven days so they are paid on time.

**Supplier Balance**: Total what is still owed to one vendor before placing a new order, raising `limit` (100 by default, up to 1,000) when they have more bills, since `total_balance` counts only the bills returned.

**Overdue Alerts**: Post the overdue bills to a team channel each morning.
<!-- END MANUAL -->

---

## Quick Books Get Bill

### What it is
Get one QuickBooks Online bill, with its lines, expense accounts and what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
Reads one bill by its QuickBooks id, with its lines and its balance. An account-based line names the expense account it is booked to (`account_name`), while an item-based line names its product or service, quantity and unit price instead. The id must be QuickBooks' own number for the bill, such as `130`, not the bill number; anything but digits is refused before QuickBooks is called.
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
**Bill Review**: Read a bill's lines before approving it for payment.

**Expense Coding**: Check which expense account each account-based line was booked to.

**Payment Scheduling**: Read a bill's due date and what is still owed to schedule its payment.
<!-- END MANUAL -->

---
