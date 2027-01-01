---
description: Blocks for reading the bills a Xero organisation owes its suppliers.
layout:
  description:
    visible: false
---

# Xero Bills
<!-- MANUAL: file_description -->
Blocks for reading the bills a Xero organisation owes its suppliers. Each connection is one Xero organisation, picked at Xero's sign-in; connect again to add another. Self-hosted AutoGPT needs a Xero app's `XERO_CLIENT_ID` and `XERO_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. A new Xero app starts on Xero's free Starter plan, which allows at most 5 connected organisations and 1,000 API calls per organisation a day.
<!-- END MANUAL -->

## Xero Find Bills

### What it is
Find Xero bills from suppliers that are unpaid, overdue, paid or still drafts, for one supplier, by number or by due date.

### How it works
<!-- MANUAL: how_it_works -->
Asks Xero for bills filtered by status, supplier and due date, soonest due first. With no `status` set it finds unpaid bills. For `overdue` it first asks Xero for the organisation's time zone, and fails if that lookup fails, because it can't tell what day it is there. A bill number replaces the status filter but still combines with the supplier and dates, and can match several bills if suppliers use the same number; one containing a comma is refused. It returns at most `limit` (100 by default, up to 1,000), so `total_due`, converted to the organisation's base currency at each bill's exchange rate, counts only the bills returned, including any drafts among them.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| status | unpaid: approved and still owed; overdue: owed and past its due date where the organisation is; paid: paid in full; draft: not approved yet (draft or awaiting approval), so not in the books; any: every status, voided and deleted included | "any" \| "unpaid" \| "overdue" \| "paid" \| "draft" | No |
| contact_id | Only this supplier's bills (from Find Xero Contacts) | str | No |
| bill_number | Only the bill with this number, as the supplier wrote it, whatever its status | str | No |
| due_from | Only bills due on or after this date | str (date) | No |
| due_to | Only bills due on or before this date | str (date) | No |
| limit | Most bills to return, soonest due first | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| bills | Matching bills with their lines, soonest due first | List[XeroBill] |
| total_due | What the returned bills still have owing, in the organisation's base currency | float |
| has_more | True when the list is full, so there may be more bills and total_due covers only these; raise limit or narrow the dates | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Bills Due Soon**: List the unpaid bills due in the next seven days so they are paid on time.

**Supplier Balance**: Total what is still owed to one supplier before placing a new order, raising `limit` if they have more than 100 unpaid bills.

**Approval Queue**: List the draft bills each morning so someone can approve them in Xero.
<!-- END MANUAL -->

---

## Xero Get Bill

### What it is
Get one Xero bill, with its lines, expense accounts and what is still owed.

### How it works
<!-- MANUAL: how_it_works -->
Reads one bill by its Xero id, with its lines, tax and what is still owed, in the bill's own currency. Each line gives the code of the account it is booked to, not the account's name; Find Xero Accounts has the names. The id must be Xero's own, such as `22b3fab4-ef56-4d70-a110-a7cc3c1a26cd`, not the bill number; anything else is refused before Xero is called, and the id of a sales invoice gives an error.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| bill_id | The bill's id (from Find Xero Bills), not its number | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| bill | The bill | XeroBill |

### Possible use case
<!-- MANUAL: use_case -->
**Bill Review**: Read a bill's lines before approving it for payment.

**Expense Coding**: Check which account code each line of a bill was booked to.

**Payment Scheduling**: Read a bill's due date and what is still owed to schedule its payment.
<!-- END MANUAL -->

---
