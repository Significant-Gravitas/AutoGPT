---
description: Blocks for replying to an Outlook email, or drafting a reply to check first.
layout:
  description:
    visible: false
---

# Outlook Answer Mail
<!-- MANUAL: file_description -->
Blocks for replying to an Outlook email, or drafting a reply to check first. They use the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve mail access before anyone can connect.
<!-- END MANUAL -->

## Outlook Draft Reply

### What it is
Write a reply to an email and save it in your Outlook Drafts folder, in the same conversation and with the original quoted below, for you to check and send yourself. Nothing is sent.

### How it works
<!-- MANUAL: how_it_works -->
The block has Outlook start the reply in the same conversation, puts your text above the quoted original, and leaves it in your Drafts folder. Nothing is sent. It picks recipients the same way as Reply to Outlook Email.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| cc | Email addresses to copy | List[str] | No |
| bcc | Email addresses to copy without others seeing | List[str] | No |
| content_type | 'auto' sends HTML when the text has tags, or force 'plain' or 'html' | "auto" \| "plain" \| "html" | No |
| attachments | Files to attach. Most mailboxes send at most 35 MB in all; Outlook takes no file over 150 MB, and AutoGPT's own file limit may be lower. | List[str (file)] | No |
| message_id | ID of the message to reply to, from Find Outlook Emails | str | Yes |
| body | What to say, as plain text or HTML. The original is quoted below it. | str | Yes |
| reply_all | Reply to everyone on the message, not only its sender | bool | No |
| to | Send to these addresses instead of the ones Outlook picks | List[str] | No |
| subject | Replaces the usual 'Re:' subject | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| draft_id | ID of the draft, which stays the same once it is sent | str |
| conversation_id | ID of the conversation it is in | str |
| draft_link | Opens the draft in Outlook | str |
| to | Who the reply is addressed to | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**Suggested replies**: Draft an answer to each new enquiry so that you only have to read it and press send.

**Tricky messages**: Prepare a careful first version of a reply to a complaint.
<!-- END MANUAL -->

---

## Outlook Reply

### What it is
Reply to an email in Outlook, in the same conversation and with the original quoted below. Microsoft accepts the message first and delivers it afterwards, so an address that doesn't exist shows up later as a bounce email in the Inbox.

### How it works
<!-- MANUAL: how_it_works -->
The block has Outlook start the reply, so it stays in the same conversation, then puts your text above the quoted original and sends it. A sender who asked for replies at another address gets them there. `reply_all` includes everyone on the original message, and `cc` adds people to them. `to` replaces the recipients Outlook would pick.

As with sending, `accepted` means Microsoft took the message and will deliver it.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| cc | Email addresses to copy | List[str] | No |
| bcc | Email addresses to copy without others seeing | List[str] | No |
| content_type | 'auto' sends HTML when the text has tags, or force 'plain' or 'html' | "auto" \| "plain" \| "html" | No |
| attachments | Files to attach. Most mailboxes send at most 35 MB in all; Outlook takes no file over 150 MB, and AutoGPT's own file limit may be lower. | List[str (file)] | No |
| message_id | ID of the message to reply to, from Find Outlook Emails | str | Yes |
| body | What to say, as plain text or HTML. The original is quoted below it. | str | Yes |
| reply_all | Reply to everyone on the message, not only its sender | bool | No |
| to | Send to these addresses instead of the ones Outlook picks | List[str] | No |
| subject | Replaces the usual 'Re:' subject | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message, which stays the same once it is in Sent Items. It can take a moment to appear there. | str |
| conversation_id | ID of the conversation, to look for replies later | str |
| status | 'accepted': Microsoft took the message and will deliver it | str |
| to | Who the reply went to | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**Quick answers**: Reply to common questions, such as opening hours, as they arrive.

**Booking confirmations**: Answer a request with the time you have put in the calendar.
<!-- END MANUAL -->

---
