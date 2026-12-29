---
description: Blocks for finding and adding a Jobber account's clients and their service addresses, which Jobber calls properties.
layout:
  description:
    visible: false
---

# Jobber Clients
<!-- MANUAL: file_description -->
Blocks for finding and adding a Jobber account's clients and their service addresses, which Jobber calls properties. Each block works on the Jobber account that one of its admins connected through Jobber's sign-in; self-hosted AutoGPT needs a Jobber app's `JOBBER_CLIENT_ID` and `JOBBER_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled. Until Jobber approves that app, it can connect to at most 5 paying Jobber accounts. Connect with your own Jobber login: when the same Jobber admin connects again from another AutoGPT account, Jobber stops renewing the earlier connection, which then asks to be reconnected. Removing the connection here affects only that connection; to disconnect AutoGPT from the Jobber account completely, for everyone, an admin removes it from the account's connected apps in Jobber.
<!-- END MANUAL -->

## Jobber Create Client

### What it is
Add a client to Jobber, with their service address as a property. It first looks for an active client with the same email or phone, and returns that one instead of adding a duplicate. It adds the address to them if they lack it, and leaves their name and contact details as they are. The match is on the email or phone given, which nobody has confirmed is theirs.

### How it works
<!-- MANUAL: how_it_works -->
Needs a first, last or company name and an email or phone number. It first searches Jobber for active clients with the same email (ignoring case) or the same phone number (comparing the whole number, where one may leave out the 1 of the US and Canada, or have a leading zero in place of another country's code), checking the first 20 results of each search and the 20 clients added in the last two minutes, which Jobber's search may not include yet. The one client with both is taken, or else the only client with either; they are returned with `created` false and their name and contact details unchanged. If several clients fit, the block fails without changing anything, so you can pick one with Find Jobber Clients. Archived clients are ignored. A street address given for an existing client is matched against all their properties by street, unit and postal code, or by city when either has no postal code, and is added if none matches. When there is no postal code or city on both sides to compare, their only property with that street and unit is used; if there are several, the block fails and asks for the city and postal code. Without a street, the rest of the address is ignored: a new client is created without a property, and an existing client's properties are neither looked up nor added to. Each addition is sent once and never retried, so if Jobber does not answer or its reply is incomplete, check Jobber before running it again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| street | Street address of the service | str | No |
| unit | Apartment, unit or suite | str | No |
| city | City | str | No |
| province | State or province | str | No |
| postal_code | ZIP or postal code | str | No |
| country | Country, e.g. US | str | No |
| first_name | First name | str | No |
| last_name | Last name | str | No |
| company_name | Company name, for a business client | str | No |
| email | Email address | str | No |
| phone | Phone number | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| client_id | ID of the client | str |
| client_url | The client's page in Jobber | str |
| created | False when a client with this email or phone already existed, and was returned instead of adding a duplicate | bool |
| property_id | ID of the service address given. For a client already in Jobber, that is the matching property they have, or one added to them when the address is new. Left out when no street is given. | str |

### Possible use case
<!-- MANUAL: use_case -->
**New Caller**: Add a first-time caller with their phone number and service address before opening a request.

**Website Leads**: Turn each contact form submission into a Jobber client without adding the same person twice.

**Repeat Customers**: Add the new address when an existing client books work at a second home.
<!-- END MANUAL -->

---

## Jobber Create Property

### What it is
Add a service address (property) to an existing Jobber client. An address the client already has is returned instead of being added twice.

### How it works
<!-- MANUAL: how_it_works -->
Checks all the client's properties for the same street, unit and postal code, or the same city when either has no postal code, ignoring case, spacing, periods and commas. When there is no postal code or city on both sides to compare, the client's only property with that street and unit counts as the match; if there are several, the block fails and asks for the city and postal code. A match is returned with `created` false; otherwise the address is added. Another unit in the same building is a separate property, and spellings such as `St` and `Street` count as different streets. The addition is sent once and never retried, and the block fails if the account has no client with that ID.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| street | Street address of the service | str | Yes |
| unit | Apartment, unit or suite | str | No |
| city | City | str | No |
| province | State or province | str | No |
| postal_code | ZIP or postal code | str | No |
| country | Country, e.g. US | str | No |
| client_id | Client ID from Find Jobber Clients or Create Jobber Client | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| service_address | The property, with its address and link | JobberProperty |
| property_id | ID of the property | str |
| created | False when the client already had this address, which was returned instead of adding a duplicate | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Second Location**: Add a client's rental house so work there is booked to the right address.

**Property Managers**: Add each new building a management company takes on to its client record.

**Moved House**: Add the new address when a client says they have moved.
<!-- END MANUAL -->

---

## Jobber List Client Properties

### What it is
List a Jobber client's service addresses (properties), to pick the one a request or job is for.

### How it works
<!-- MANUAL: how_it_works -->
Reads the client's properties from Jobber, `page_size` at a time (20 by default, up to 100); when there are more, `next_cursor` fetches the next page. `property_id` is set only when the client has exactly one property. A client ID that is not in the connected account is an error, not an empty list.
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
| properties | The client's service addresses | List[JobberProperty] |
| property_id | The ID when the client has exactly one property | str |

### Possible use case
<!-- MANUAL: use_case -->
**Which Address**: Ask a client with several properties which one needs the visit.

**Request Setup**: Get the property ID that Create Jobber Request needs for a client with more than one address.

**Address Check**: Confirm the service address on file before a crew heads out.
<!-- END MANUAL -->

---

## Jobber Search Clients

### What it is
Find Jobber clients by name, email, phone or address, to see whether a caller is already a client before adding them.

### How it works
<!-- MANUAL: how_it_works -->
Runs Jobber's own client search on the text given and returns `page_size` clients at a time (20 by default, up to 100), with `next_cursor` when there are more. Archived clients are included and marked `is_archived`. `client_id` is set only when all the results fit on the first page and exactly one of them is active. Each client's `balance` is what they owe in the Jobber account's currency, with no conversion.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | Most records to return | int | No |
| cursor | next_cursor from an earlier run of this block, for the next page | str | No |
| search | Name, email, phone number or address to look for | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| next_cursor | Pass as cursor for the next page; empty on the last page | str |
| clients | Matching clients, with contact details and links | List[JobberClient] |
| client_id | The ID when exactly one active client matches | str |

### Possible use case
<!-- MANUAL: use_case -->
**Who's Calling**: Look up an incoming phone number to greet the client by name.

**Balance Check**: See what a client owes before booking more work.

**Client Lookup**: Get a client's ID by name for the job, invoice and request blocks.
<!-- END MANUAL -->

---
