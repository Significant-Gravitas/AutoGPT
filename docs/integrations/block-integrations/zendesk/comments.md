---
description: 'Blocks for adding to a Zendesk ticket''s conversation: a public reply the requester sees, or an internal note only agents see.'
layout:
  description:
    visible: false
---

# Zendesk Comments
<!-- MANUAL: file_description -->
Blocks for adding to a Zendesk ticket's conversation: a public reply the requester sees, or an internal note only agents see. Connect Zendesk with your account's server (yourcompany.zendesk.com), your agent email as the username and an API token as the password; an admin creates tokens in Admin Center under Apps and integrations > APIs > Zendesk API. The login is only ever sent to that server.
<!-- END MANUAL -->

## Zendesk Add Internal Note

### What it is
Add an internal note to a Zendesk ticket: Zendesk agents see it, the requester does not.

### How it works
<!-- MANUAL: how_it_works -->
Adds a comment marked not public through an update of the ticket, which is how Zendesk adds comments. Agents see it; the requester does not. The request is sent once.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| ticket_id | The ticket's number | int | Yes |
| body | The note, for Zendesk agents only | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| ticket | The ticket after the note | ZendeskTicket |

### Possible use case
<!-- MANUAL: use_case -->
**Triage Notes**: Record an expert's triage summary on the ticket for the team.

**Linked Work**: Note the Linear issue that tracks the bug a customer reported.

**Hand-over Notes**: Leave context for the next person when a ticket changes hands.
<!-- END MANUAL -->

---

## Zendesk Reply To Ticket

### What it is
Post a public reply on a Zendesk ticket. The requester sees it, and the account's triggers may email it to them.

### How it works
<!-- MANUAL: how_it_works -->
Adds a public comment through an update of the ticket. The requester sees it, and the account's triggers may email it to them. The request is sent once, so a server error cannot post the reply twice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| ticket_id | The ticket's number | int | Yes |
| body | The reply the requester reads | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| ticket | The ticket after the reply | ZendeskTicket |

### Possible use case
<!-- MANUAL: use_case -->
**Approved Answers**: Send a reply an expert drafted and you approved, such as the answer to a refund question.

**Fix Announcements**: Tell the customers on an outage's tickets that the fix has shipped.

**Missing Details**: Ask a customer for what a ticket lacks, such as an order number.
<!-- END MANUAL -->

---
