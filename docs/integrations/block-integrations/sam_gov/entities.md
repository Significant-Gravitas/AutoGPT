---
description: Blocks for checking public SAM.gov entity registrations.
layout:
  description:
    visible: false
---

# Sam Gov Entities
<!-- MANUAL: file_description -->
Blocks for checking public SAM.gov entity registrations. Each block runs on your own SAM.gov public API key: sign in at sam.gov, open Account Details from your profile, and reveal the Public API Key with the one-time code SAM.gov emails you. A key without a SAM.gov role allows 10 requests a day and one with a role allows 1,000.
<!-- END MANUAL -->

## Sam Gov Get Registration

### What it is
Check a public SAM.gov registration by UEI: whether it is active or expired and when it expires. A business that opted out of public display is reported as not found, so not found does not mean the business is unregistered or ineligible.

### How it works
<!-- MANUAL: how_it_works -->
Calls the SAM.gov Entity Management API (`/entity-information/v4/entities`) for exactly one 12-character UEI and reads only the public `entityRegistration` section. When SAM.gov returns a publicly displayed registration for that UEI, the block outputs the legal business name, the registration status (such as Active or Expired) and the registration expiration date.

`found` is false when SAM.gov has no registered entity for the UEI or the entity opted out of public display. That is not proof the business is unregistered or ineligible, so check sam.gov directly before relying on it for a bid.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| uei | The business's 12-character Unique Entity ID (UEI) | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| found | Whether SAM.gov returned a public registration for this UEI. False is not proof the business is unregistered or ineligible: a business that opted out of public display looks the same as one that never registered. | bool |
| legal_name | Registered legal business name | str |
| registration_status | SAM.gov registration status, such as Active or Expired | str |
| expiration_date | Registration expiration date (YYYY-MM-DD), when published | str |

### Possible use case
<!-- MANUAL: use_case -->
A small contractor checks its own UEI once a month and gets a reminder when the registration is within 60 days of expiring, since an expired SAM.gov registration blocks federal awards. It can also check a prospective teaming partner's UEI before naming them in a proposal.
<!-- END MANUAL -->

---
