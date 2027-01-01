---
description: Blocks for opening service requests in Jobber and looking up a client's jobs and invoices.
layout:
  description:
    visible: false
---

# Jobber Work
<!-- MANUAL: file_description -->
Blocks for opening service requests in Jobber and looking up a client's jobs and invoices. Each block works on the Jobber account that one of its admins connected through Jobber's sign-in; self-hosted AutoGPT needs a Jobber app's `JOBBER_CLIENT_ID` and `JOBBER_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. Until Jobber approves that app, it can connect to at most 5 paying Jobber accounts. Connect with your own Jobber login: when the same Jobber admin connects again from another AutoGPT account, Jobber stops renewing the earlier connection, which then asks to be reconnected. Removing the connection here affects only that connection; to disconnect AutoGPT from the Jobber account completely, for everyone, an admin removes it from the account's connected apps in Jobber.
<!-- END MANUAL -->

## Jobber Create Request

### What it is
Open a service request in Jobber for the team to review. It schedules no work, sends no quote and sends nothing to the client.

### How it works
<!-- MANUAL: how_it_works -->
Creates a request in Jobber with a title of up to 255 characters for the client and, if given, the property. It creates no job, visit or quote and asks Jobber to message no one. The block does not check whether the client has several properties or a similar request already, so running it twice opens two requests. The request is sent once and never retried; if Jobber does not answer, check Jobber before running it again. If Jobber refuses it, the block fails with Jobber's reason.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| client_id | Client ID from Find Jobber Clients or Create Jobber Client | str | Yes |
| property_id | Property ID of the service address, from List Jobber Client Properties; needed when the client has more than one | str | No |
| title | What the client needs, e.g. 'Water heater leaking' | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| request | The new request | JobberRequest |
| request_id | ID of the new request | str |
| request_url | The request's page in Jobber | str |

### Possible use case
<!-- MANUAL: use_case -->
**After-Hours Calls**: Open a request from a voicemail so the office sees it in the morning.

**Website Enquiries**: Turn a "request a quote" form into a Jobber request for the team to review.

**Emailed Repairs**: Open a request when a client emails that something is broken.
<!-- END MANUAL -->

---

## Jobber List Client Invoices

### What it is
List a Jobber client's invoices, most recently created first, with status, due date and what is still owed on each: to answer billing questions or plan a reminder. The client's total balance is on Find Jobber Clients.

### How it works
<!-- MANUAL: how_it_works -->
Reads the client's invoices of every status, including drafts and paid ones, sorted by issue date with the latest first, `page_size` at a time (20 by default, up to 100), with `next_cursor` when there are more. `total` and `balance` are the amounts Jobber reports, with no currency given or converted, and are not added up. It only reads: no invoice is sent and no payment is taken. A client ID that is not in the connected account is an error, not an empty list.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | Most records to return | int | No |
| cursor | next_cursor from an earlier run of this block, for the next page | str | No |
| client_id | Client ID from Find Jobber Clients or Create Jobber Client | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| next_cursor | Pass as cursor for the next page; empty on the last page | str |
| invoices | Invoices with number, status, dates, total, balance and link | List[JobberInvoice] |

### Possible use case
<!-- MANUAL: use_case -->
**Billing Questions**: Tell a client which invoices are still open and when each is due.

**Payment Reminders**: Find a client's `past_due` invoices and draft a reminder for you to send.

**Before the Next Visit**: Check for unpaid invoices before booking more work.
<!-- END MANUAL -->

---

## Jobber List Client Jobs

### What it is
List a Jobber client's jobs, newest first, with status, schedule and total: to answer 'when are you coming?'

### How it works
<!-- MANUAL: how_it_works -->
Reads the client's jobs of every status, sorted by job number with the highest first, `page_size` at a time (20 by default, up to 100), with `next_cursor` when there are more. The order is not by scheduled date, so the next job due may not be first. `start_at` and `end_at` are the job's own dates, not a list of its visits, and can be empty; `total` is the amount Jobber reports, with no currency given. A client ID that is not in the connected account is an error, not an empty list.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | Most records to return | int | No |
| cursor | next_cursor from an earlier run of this block, for the next page | str | No |
| client_id | Client ID from Find Jobber Clients or Create Jobber Client | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| next_cursor | Pass as cursor for the next page; empty on the last page | str |
| jobs | Jobs with number, status, schedule, total and link | List[JobberJob] |

### Possible use case
<!-- MANUAL: use_case -->
**When Are You Coming?**: Answer a client asking when their job is scheduled to start.

**Past Work**: See what was done for a client before quoting a repeat job.

**Ready to Bill**: Spot a client's jobs marked `requires_invoicing`.
<!-- END MANUAL -->

---
