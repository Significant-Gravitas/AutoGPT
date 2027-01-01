---
description: Check income tax challan payments, through Sandbox.co.in.
layout:
  description:
    visible: false
---

# Sandbox.co.in Challans
<!-- MANUAL: file_description -->
Check income tax challan payments, through Sandbox.co.in.
<!-- END MANUAL -->

## Get India Tax Challan Status

### What it is
Check whether an Indian income tax challan was paid, by its challan reference number (CRN) and the PAN or TAN it was made for.

### How it works
<!-- MANUAL: how_it_works -->
Sends the challan reference number (CRN) and the PAN or TAN the challan was made for to Sandbox, which asks the Income Tax Department for its payment status. The block tells a PAN from a TAN by its pattern.

No OTP is needed, but Sandbox asks for the taxpayer's consent and a reason of at least 20 characters, and the block refuses to run without them. A paid challan comes with the day it was paid, in India's time zone.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| crn | The challan reference number (CRN): 14 digits | str | Yes |
| pan_or_tan | The PAN or TAN the challan was made for | str | Yes |
| taxpayer_consented | Whether the taxpayer agreed to this check: yourself for your own challan, or your client. Sandbox refuses it without consent | bool | No |
| reason | Why you are checking, in at least 20 characters, such as confirming an advance tax payment | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| status | paid, payment_not_initiated, payment_initiated, payment_failed, no_response_from_bank (check again later) or expired (make a new challan) | str |
| paid | Whether the tax was paid | bool |
| paid_on | The day it was paid, YYYY-MM-DD in India; empty unless paid | str |

### Possible use case
<!-- MANUAL: use_case -->
**Advance Tax Follow-up**: Confirm each advance tax challan was paid before its due date.

**Client Check**: Confirm a client's self-assessment tax went through before filing their return.

**Failed Payments**: Find challans that failed or expired, so a new one can be made.
<!-- END MANUAL -->

---
