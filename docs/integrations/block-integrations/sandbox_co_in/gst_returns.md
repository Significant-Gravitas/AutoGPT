---
description: See which GST returns a business has filed, through Sandbox.co.in.
layout:
  description:
    visible: false
---

# Sandbox.co.in GST Returns
<!-- MANUAL: file_description -->
See which GST returns a business has filed, through Sandbox.co.in.
<!-- END MANUAL -->

## Track India GST Returns

### What it is
See which GST returns (GSTR-1, GSTR-3B and others) an Indian business has filed in a financial year, with the periods and filing dates. Use it to check that a supplier files on time.

### How it works
<!-- MANUAL: how_it_works -->
Asks Sandbox's public return tracker for every return filed under the GSTIN in a financial year, April to March; an empty year means the current one in India. Returns come back latest period first, with the filing date and acknowledgement number, and `latest` names the last period filed for each kind of return.

`return_type` keeps one kind however it is written, so `GSTR-3B`, `gstr 3b` and `GSTR3B` match the same returns. A year with nothing filed gives an empty list. No OTP or GST portal login is needed.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| gstin | The business's GSTIN: 15 letters and digits | str | Yes |
| financial_year | The April-to-March year to list, like 2025-26. Empty for the current one | str | No |
| return_type | Only this return, like GSTR-1 or GSTR-3B. Empty for all | str | No |
| accept_cached | Accept an answer Sandbox kept from an earlier lookup: faster, but it may be out of date | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| returns | Returns filed for the year, latest period first; empty when none were | List[GSTReturnFiling] |
| latest | The latest period filed for each return, like {"GSTR-1": "2025-09"} | Dict[str, str] |
| financial_year | The year listed, FY 2025-26 | str |

### Possible use case
<!-- MANUAL: use_case -->
**Input Tax Credit Check**: Confirm a supplier filed GSTR-1 for the month before you claim credit on their invoice.

**Supplier Compliance Review**: Flag suppliers who are months behind on GSTR-3B.

**Audit Preparation**: List every return a business filed in a year before its accounts are reviewed.
<!-- END MANUAL -->

---
