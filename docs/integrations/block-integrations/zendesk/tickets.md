# Zendesk Tickets
<!-- MANUAL: file_description -->
Blocks for finding, reading, opening and changing tickets in a Zendesk Support account. Connect Zendesk with your account's server (yourcompany.zendesk.com), your agent email as the username and an API token as the password; an admin creates tokens in Admin Center under Apps and integrations > APIs > Zendesk API. The login is only ever sent to that server.
<!-- END MANUAL -->

## Zendesk Create Ticket

### What it is
Create a Zendesk ticket with a subject and first message, for a requester by email, whom the account's triggers may email.

### How it works
<!-- MANUAL: how_it_works -->
Sends one create request to Zendesk's Tickets API with the subject and the body as the ticket's first comment. A requester email attaches the ticket to that customer, and Zendesk adds them as a user if they are new; with no email the connected agent is the requester. The request is never retried, so a server error after Zendesk saved the ticket cannot open a second one.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| subject | The ticket's subject | str | Yes |
| body | The first message on the ticket, which the requester sees | str | Yes |
| requester_email | Who the ticket is for; Zendesk adds them as a user if they are new. Empty makes you the requester | str | No |
| requester_name | The requester's name, used when Zendesk adds them | str | No |
| priority | The ticket's priority | "low" \| "normal" \| "high" \| "urgent" | No |
| tags | Tags to put on the ticket | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| ticket_id | The new ticket's number | int |
| ticket | The new ticket | ZendeskTicket |

### Possible use case
<!-- MANUAL: use_case -->
Turn an email or a form submission into a ticket for the customer who sent it, tagged by topic.
<!-- END MANUAL -->

---

## Zendesk Get Ticket

### What it is
Get a Zendesk ticket with its replies and internal notes, and who asked.

### How it works
<!-- MANUAL: how_it_works -->
Reads the ticket, then its comments newest first, and returns up to the latest 100 in the order they were written. Each comment says whether it is public or an internal note.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| ticket_id | The ticket's number | int | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| ticket | The ticket | ZendeskTicket |
| comments | Its latest 100 replies and notes, oldest first; public is false for an internal note | List[ZendeskComment] |

### Possible use case
<!-- MANUAL: use_case -->
Give an expert the whole conversation on a ticket so it can summarise it or draft the next reply.
<!-- END MANUAL -->

---

## Zendesk List View Tickets

### What it is
List the tickets in a Zendesk view, such as 'Unassigned tickets' or a team's queue.

### How it works
<!-- MANUAL: how_it_works -->
Lists the tickets in a Zendesk view, up to 100, in the order the view sorts them. The view's id is the number at the end of its address in Zendesk.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| view_id | The view's id: the number at the end of its address in Zendesk (/agent/filters/<id>) | int | Yes |
| limit | Most tickets to return (1-100) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tickets | Tickets in the view, in the view's order | List[ZendeskTicket] |

### Possible use case
<!-- MANUAL: use_case -->
Work through the 'Unassigned tickets' queue on a schedule, triaging each new ticket.
<!-- END MANUAL -->

---

## Zendesk Search Tickets

### What it is
Search a Zendesk account's tickets with Zendesk's search syntax, such as status:open, and words from the ticket.

### How it works
<!-- MANUAL: how_it_works -->
Runs a Zendesk search limited to tickets and returns up to 100 of them, with the total number that match. The query uses Zendesk's search syntax, such as `status:open`, and plain words match the ticket's text.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| query | Zendesk search terms, e.g. 'status:open refund'; empty finds every ticket | str | No |
| limit | Most tickets to return (1-100) | int | No |
| sort_by | Field to sort by | "updated_at" \| "created_at" \| "priority" \| "status" | No |
| sort_order | Newest or largest first (desc) or last (asc) | "asc" \| "desc" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| tickets | Matching tickets | List[ZendeskTicket] |
| total | How many tickets match in all | int |

### Possible use case
<!-- MANUAL: use_case -->
Find the open tickets that mention a refund, to answer them together.
<!-- END MANUAL -->

---

## Zendesk Update Ticket

### What it is
Set a Zendesk ticket's status, priority or assignee. The account's triggers may email the requester when it is solved.

### How it works
<!-- MANUAL: how_it_works -->
Sets only the fields you give: status, priority or assignee. Setting the same values twice changes nothing, so a throttled or failed request is retried. Solving a ticket may email the requester, depending on the account's triggers.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| ticket_id | The ticket's number | int | Yes |
| status | New status; empty leaves it as it is | "open" \| "pending" \| "hold" \| "solved" | No |
| priority | New priority; empty leaves it as it is | "low" \| "normal" \| "high" \| "urgent" | No |
| assignee_id | User id of the agent to assign; empty leaves it as it is | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| ticket | The ticket after the change | ZendeskTicket |

### Possible use case
<!-- MANUAL: use_case -->
Mark a ticket pending after a reply asks the customer a question, or raise its priority when an expert spots an outage.
<!-- END MANUAL -->

---
