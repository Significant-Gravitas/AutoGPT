---
description: Verify Indian PANs with the Income Tax Department, through Sandbox.co.in.
layout:
  description:
    visible: false
---

# Sandbox.co.in PAN
<!-- MANUAL: file_description -->
Verify Indian PANs with the Income Tax Department, through Sandbox.co.in.
<!-- END MANUAL -->

## Verify India PAN

### What it is
Verify an Indian PAN (Permanent Account Number) with the Income Tax Department: whether it is valid, whether the name and date of birth match, and whether it is linked to Aadhaar. Needs the holder's consent.

### How it works
<!-- MANUAL: how_it_works -->
Sends the PAN, the name and the date of birth (or of incorporation) to Sandbox's PAN verification, with the holder's consent and the reason for the check, both of which Sandbox requires. The block refuses to run until consent is given and the reason has at least 20 characters.

The reply says whether the PAN is valid, whether the name and date match the department's record, and whether the PAN is linked to Aadhaar. A PAN whose holder has died, or whose company was liquidated or merged, is still valid, so `event_marked` flags it and `remarks` names the event. Nothing else the department holds is returned.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| pan | The PAN to verify: ten letters and digits | str | Yes |
| name | The name exactly as on the PAN card | str | Yes |
| date_of_birth | Date of birth, or of incorporation for a business: YYYY-MM-DD, or DD/MM/YYYY as on the card | str | Yes |
| holder_consented | Whether the PAN holder agreed to this check. Sandbox refuses it without their consent | bool | No |
| reason | Why you are checking, in at least 20 characters, such as verifying a supplier before paying them | str | Yes |
| accept_cached | Accept an answer Sandbox kept from an earlier lookup: faster, but it may be out of date | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| valid | Whether the PAN exists and is valid. A valid PAN can still be marked with the holder's death, a liquidation or a merger: check event_marked before paying | bool |
| event_marked | Whether the department marks an event on this valid PAN, such as the holder's death, a liquidation or a merger; remarks says which | bool |
| status | The department's words for it, such as Existing and Valid | str |
| category | individual, company, trust, firm and so on | str |
| name_matches | Whether the name matches the department's record | bool |
| date_of_birth_matches | Whether the date matches the department's record | bool |
| aadhaar_linked | Whether the PAN is linked to Aadhaar; not_applicable for businesses. An individual's unlinked PAN may be inoperative, which raises the TDS on payments to them | "yes" \| "no" \| "not_applicable" \| "unknown" |
| remarks | Anything the department notes, such as a holder who has died or a company that has merged | str |

### Possible use case
<!-- MANUAL: use_case -->
**Supplier Onboarding**: Verify a supplier's PAN and name before their first payment.

**TDS Rate Check**: See whether an individual contractor's PAN is linked to Aadhaar, since an inoperative PAN raises the TDS to deduct.

**Payroll Setup**: Verify a new employee's PAN before their first salary.
<!-- END MANUAL -->

---
