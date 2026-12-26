---
description: A block for forwarding an Outlook email, with its files and a note of your own.
layout:
  description:
    visible: false
---

# Outlook Forward Mail
<!-- MANUAL: file_description -->
A block for forwarding an Outlook email, with its files and a note of your own. It uses the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve mail access before anyone can connect.
<!-- END MANUAL -->

## Outlook Forward

### What it is
Forward an Outlook email to other people, with its files and a note of your own. Microsoft accepts the message first and delivers it afterwards, so an address that doesn't exist shows up later as a bounce email in the Inbox.

### How it works
<!-- MANUAL: how_it_works -->
The block has Outlook start the forward, which brings the original message and its files, then adds your note, any extra files and copies, and sends it. Turn off `include_original_files` to leave out the attached files; pictures shown inside the message stay.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| cc | Email addresses to copy | List[str] | No |
| bcc | Email addresses to copy without others seeing | List[str] | No |
| content_type | 'auto' sends HTML when the text has tags, or force 'plain' or 'html' | "auto" \| "plain" \| "html" | No |
| attachments | Files to attach. Most mailboxes send at most 35 MB in all; Outlook takes no file over 150 MB, and AutoGPT's own file limit may be lower. | List[str (file)] | No |
| message_id | ID of the message to forward, from Find Outlook Emails | str | Yes |
| to | Email addresses to forward it to | List[str] | Yes |
| body | A note to put above the forwarded message, as plain text or HTML | str | No |
| subject | Replaces the usual 'Fw:' subject | str | No |
| include_original_files | Pass on the files attached to the original message | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message, which stays the same once it is in Sent Items. It can take a moment to appear there. | str |
| conversation_id | ID of the conversation, to look for replies later | str |
| status | 'accepted': Microsoft took the message and will deliver it | str |

### Possible use case
<!-- MANUAL: use_case -->
**Hand over a job**: Forward a customer's request to the crew member who covers their area.

**Bookkeeping**: Forward supplier invoices to your accountant's inbox.
<!-- END MANUAL -->

---
