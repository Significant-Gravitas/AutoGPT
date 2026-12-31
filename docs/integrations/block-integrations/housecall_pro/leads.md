---
description: Add leads to Housecall Pro.
layout:
  description:
    visible: false
---

# Housecall Pro Leads
<!-- MANUAL: file_description -->
Add leads to Housecall Pro for the team to follow up.
<!-- END MANUAL -->

## Housecall Pro Create Lead

### What it is
Add a lead to Housecall Pro for a customer who is already there, for the office to follow up. It schedules no work and sends no estimate. If the company gets API leads in its Job Inbox, Housecall Pro may text the customer an automatic reply; that can't be turned off here. Every run adds another lead.

### How it works
<!-- MANUAL: how_it_works -->
Adds a lead for a customer who is already in Housecall Pro, with a note, an address and a lead source if given. Housecall Pro leaves out a lead source it doesn't have, without an error, so check that it comes back on the lead. It schedules no work. If the company gets API leads in its Job Inbox, Housecall Pro may text the customer an automatic reply. Every run adds another lead, and the change is sent once: if Housecall Pro's reply is lost, the error says to check there before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| customer_id | Customer ID from Find Housecall Pro Customers or Create Housecall Pro Customer | str | Yes |
| note | What they need, such as 'Wants a quote for a new furnace' | str | Yes |
| address_id | ID of the service address the lead is about | str | No |
| lead_source | Where the lead came from, named as in Housecall Pro's own lead sources. It leaves out a name it does not have, without an error | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| lead | The new lead | HousecallProLead |
| lead_id | ID of the new lead | str |

### Possible use case
<!-- MANUAL: use_case -->
**After-Hours Enquiries**: Save a night-time message as a lead for the morning.

**Ad Tracking**: Record which campaign a new enquiry came from.
<!-- END MANUAL -->

---
