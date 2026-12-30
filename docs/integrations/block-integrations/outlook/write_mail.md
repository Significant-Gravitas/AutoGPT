---
description: Blocks for sending a new Outlook email, or saving one as a draft to check first.
layout:
  description:
    visible: false
---

# Outlook Write Mail
<!-- MANUAL: file_description -->
Blocks for sending a new Outlook email, or saving one as a draft to check first. They use the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve mail access before anyone can connect.
<!-- END MANUAL -->

## Outlook Create Draft

### What it is
Save an email in your Outlook Drafts folder, with files if you like, for you to check and send yourself. Nothing is sent.

### How it works
<!-- MANUAL: how_it_works -->
The block saves the message and its files in your Drafts folder and returns a link that opens it in Outlook. Nothing is sent. If a file can't be added, the block tries to remove the unfinished draft, and the error says so if it is still there.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| cc | Email addresses to copy | List[str] | No |
| bcc | Email addresses to copy without others seeing | List[str] | No |
| content_type | 'auto' sends HTML when the text has tags, or force 'plain' or 'html' | "auto" \| "plain" \| "html" | No |
| attachments | Files to attach. Most mailboxes send at most 35 MB in all; Outlook takes no file over 150 MB, and AutoGPT's own file limit may be lower. | List[str (file)] | No |
| to | Email addresses to send to | List[str] | Yes |
| subject | Subject line | str | Yes |
| body | Message, as plain text or HTML | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| draft_id | ID of the draft, which stays the same once it is sent | str |
| conversation_id | ID of the conversation it is in | str |
| draft_link | Opens the draft in Outlook | str |

### Possible use case
<!-- MANUAL: use_case -->
**Check before sending**: Have an AI block write follow-ups to old quotes and leave them as drafts to look over.

**Paperwork**: Prepare a monthly statement email for each customer, ready to send after a quick check.

**Quotes with files**: Put a finished quote and its PDF in a draft, for the owner to add a personal line and send.
<!-- END MANUAL -->

---

## Outlook Send Email

### What it is
Send an email from your Outlook account, with files if you like. Microsoft accepts the message first and delivers it afterwards, so an address that doesn't exist shows up later as a bounce email in the Inbox.

### How it works
<!-- MANUAL: how_it_works -->
The block saves the message as a draft, adds the files, and then sends the draft. Sending this way gives you an ID that stays the same once the message is in Sent Items, which Microsoft's one-step send does not. Files of 3 MB or more are uploaded in parts, though most mailboxes refuse a message over 35 MB in all.

`accepted` means Microsoft took the message, not that it arrived: an address that doesn't exist shows up later as a bounce email in the Inbox. If Microsoft refuses the message, the block tries to remove the draft, and the error says so if it is still there. If the connection drops while sending, the block says so and asks you to check Sent Items instead of sending twice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| cc | Email addresses to copy | List[str] | No |
| bcc | Email addresses to copy without others seeing | List[str] | No |
| content_type | 'auto' sends HTML when the text has tags, or force 'plain' or 'html' | "auto" \| "plain" \| "html" | No |
| attachments | Files to attach. Most mailboxes send at most 35 MB in all; Outlook takes no file over 150 MB, and AutoGPT's own file limit may be lower. | List[str (file)] | No |
| to | Email addresses to send to | List[str] | Yes |
| subject | Subject line | str | Yes |
| body | Message, as plain text or HTML | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message, which stays the same once it is in Sent Items. It can take a moment to appear there. | str |
| conversation_id | ID of the conversation, to look for replies later | str |
| status | 'accepted': Microsoft took the message and will deliver it | str |

### Possible use case
<!-- MANUAL: use_case -->
**Quotes**: Send a customer their quote as a PDF as soon as it is ready.

**Reminders**: Email tomorrow's customers the evening before their appointment.

**Daily summary**: Send yourself a summary of the day's sales every evening.
<!-- END MANUAL -->

---
