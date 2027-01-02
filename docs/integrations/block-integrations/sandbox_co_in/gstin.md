---
description: Check GST registrations on India's GST Network through Sandbox.co.in.
layout:
  description:
    visible: false
---

# Sandbox.co.in GSTIN
<!-- MANUAL: file_description -->
Check GST registrations on India's GST Network through Sandbox.co.in.
<!-- END MANUAL -->

## Find India GSTINs By PAN

### What it is
Find the GSTINs (GST registrations) an Indian business holds under its PAN in one state, with each one's names and status.

### How it works
<!-- MANUAL: how_it_works -->
Sends the PAN and the state's two-digit GST code to Sandbox's public GST search, which asks the GST Network for every GSTIN registered under that PAN in the state. Each registration comes back with its names, status and dates, cancelled ones included, and a PAN with none gives an empty list.

The PAN and the state code are checked before any request, so a typo costs nothing. No OTP or GST portal login is needed.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| pan | The business's PAN: ten letters and digits | str | Yes |
| state_code | The state's two-digit GST code, the first two digits of its GSTINs: 27 is Maharashtra, 29 Karnataka, 07 Delhi | str | Yes |
| accept_cached | Accept an answer Sandbox kept from an earlier lookup: faster, but it may be out of date | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| registrations | The GSTINs under this PAN in the state, active or not, with each one's names and status; empty when there are none | List[GSTTaxpayer] |

### Possible use case
<!-- MANUAL: use_case -->
**Supplier Onboarding**: Find a new supplier's GSTIN in your state from the PAN on their paperwork.

**Registration Check**: Confirm a customer has an active GSTIN in the state you deliver to.

**Records Clean-up**: Match the suppliers in your books to their active GSTINs.
<!-- END MANUAL -->

---

## Look Up India GSTIN

### What it is
Check an Indian GSTIN (GST number) with the GST Network: whether it is registered and active, and the business's legal and trade names, address, taxpayer type and registration date. Use it to verify a supplier before paying them.

### How it works
<!-- MANUAL: how_it_works -->
Sends the GSTIN to Sandbox's public GST search, which reads the registration from the GST Network. GSTN's short field names become plain ones, its dates become `YYYY-MM-DD`, and each address becomes one line.

A GSTIN with no registration gives `found` false rather than an error, so a workflow can branch on it. The GSTIN's length is checked before any request, and no OTP or GST portal login is needed.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| gstin | The GSTIN to check: 15 letters and digits | str | Yes |
| accept_cached | Accept an answer Sandbox kept from an earlier lookup: faster, but it may be out of date | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| found | Whether the GST Network has a registration with this GSTIN; if not, active is false, the names and status are empty and taxpayer is left out | bool |
| active | Whether the registration is active | bool |
| status | Active, Cancelled, Suspended, Inactive or Provisional | str |
| legal_name | The name registered for GST | str |
| trade_name | The name it trades under | str |
| taxpayer | Everything the registration says: type, constitution, dates, addresses and what the business does | GSTTaxpayer |

### Possible use case
<!-- MANUAL: use_case -->
**Supplier Verification**: Check that a supplier's GSTIN is active and its legal name matches before paying an invoice.

**Customer Onboarding**: Fill in a new customer's legal name and address from their GSTIN.

**Cancelled Registration Alerts**: Check each supplier's GSTIN every month and flag any that are cancelled or suspended.
<!-- END MANUAL -->

---
