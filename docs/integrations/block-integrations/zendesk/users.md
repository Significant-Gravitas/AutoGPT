---
description: Blocks for looking up people in a Zendesk account, such as the customer who asked for a ticket.
layout:
  description:
    visible: false
---

# Zendesk Users
<!-- MANUAL: file_description -->
Blocks for looking up people in a Zendesk account, such as the customer who asked for a ticket. Connect Zendesk through Zendesk's own sign-in: enter your account's address (yourcompany.zendesk.com, or just yourcompany), then approve access as a Zendesk agent or admin. The connection is only ever used on that account's server. Self-hosted AutoGPT needs a Zendesk OAuth client first (`ZENDESK_CLIENT_ID` and `ZENDESK_CLIENT_SECRET`; see the backend's `.env.default`).
<!-- END MANUAL -->

## Zendesk Get User

### What it is
Get a Zendesk user by id, such as the customer who asked for a ticket: name, email, role, organization and time zone.

### How it works
<!-- MANUAL: how_it_works -->
Reads one user by id from Zendesk's Users API: name, email, role, organization and time zone.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| user_id | The user's id, e.g. a ticket's requester_id or assignee_id | int | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| user | The user | ZendeskUser |

### Possible use case
<!-- MANUAL: use_case -->
**Personal Replies**: Look up a ticket's requester to greet them by name.

**Time Zones**: Schedule a follow-up for working hours in the requester's time zone.

**Account Context**: See which organization a requester belongs to before an expert answers.
<!-- END MANUAL -->

---
