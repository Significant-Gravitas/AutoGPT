---
description: Blocks for finding Outlook emails and reading whole conversations, on Microsoft 365 work and school accounts and on personal Outlook.com accounts.
layout:
  description:
    visible: false
---

# Outlook Read Mail
<!-- MANUAL: file_description -->
Blocks for finding Outlook emails and reading whole conversations, on Microsoft 365 work and school accounts and on personal Outlook.com accounts. They use the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve mail access before anyone can connect.
<!-- END MANUAL -->

## Outlook Find Emails

### What it is
Find and read Outlook emails by words, sender, folder, date or unread status. Returns each message's text, people and list of attached files, newest first, without marking anything as read.

### How it works
<!-- MANUAL: how_it_works -->
The block asks Microsoft Graph for messages in the folder you name. With words in `search`, it uses Outlook's own search, which understands terms such as `from:`, `subject:` and `hasAttachments:true`. Microsoft can't combine a search with other filters, so the block checks unread status and exact dates itself on the results. That is why a page can hold fewer messages than you asked for and still come with a `next_page_token`. Microsoft stops a search at 1,000 results, so narrow a broad one with a sender or dates.

HTML messages are turned into readable text with their links kept. Attached files are listed by name and size without their content. Reading a message here does not mark it as read. IDs stay the same when a message moves to another folder.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| search | Words to look for, or Outlook search terms such as from:sam@example.com, subject:invoice or hasAttachments:true. Empty lists every message. | str | No |
| folder | Folder name, path or ID, e.g. Inbox, Sent Items or Clients/Smith. Empty looks in the whole mailbox. | str | No |
| unread_only | Only messages not read yet | bool | No |
| received_after | Only messages that arrived at this time or later | str (date-time) | No |
| received_before | Only messages that arrived before this time | str (date-time) | No |
| max_results | Most messages to return | int | No |
| page_token | next_page_token from an earlier run, for more of the same results. Keep every other input unchanged. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| email | Each message, one at a time | OutlookEmail |
| emails | The messages, newest first | List[OutlookEmail] |
| next_page_token | Pass as page_token for more. It can be there even when fewer messages than asked for came back. | str |

### Possible use case
<!-- MANUAL: use_case -->
**Morning triage**: Find unread messages in the Inbox since yesterday, then have an AI block sort them into quotes, bookings and everything else.

**Invoice chasing**: Search for `subject:invoice hasAttachments:true` in a supplier's folder at the end of the month.

**Lead watch**: Look for messages from a contact form's address and add each one to a CRM.
<!-- END MANUAL -->

---

## Outlook Get Conversation

### What it is
Read a whole Outlook email conversation, oldest message first, from every folder including Sent Items. Unsent drafts are included and marked.

### How it works
<!-- MANUAL: how_it_works -->
The block collects every message that shares the conversation ID, from all folders including Sent Items and Deleted Items, and returns them oldest first. Drafts are included and marked `is_draft`; `latest_email` is the newest message that is not a draft. A conversation with more than 100 messages returns the newest 100 and sets `complete` to false.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| conversation_id | Conversation ID from Find Outlook Emails or a sent message | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| emails | The conversation's messages, oldest first | List[OutlookEmail] |
| latest_email | The newest message that is not a draft, e.g. to reply to | OutlookEmail |
| complete | False when it has more than 100 messages and only the newest ones were returned | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Full context for a reply**: Read the conversation before an AI block drafts an answer, so it doesn't ask what the customer already said.

**Follow-up check**: After sending a quote, read its conversation a few days later to see whether anyone replied.
<!-- END MANUAL -->

---
