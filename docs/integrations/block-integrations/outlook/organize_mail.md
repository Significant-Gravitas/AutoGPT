---
description: Blocks for marking Outlook emails read or unread, moving them between folders, and listing the folders there are.
layout:
  description:
    visible: false
---

# Outlook Organize Mail
<!-- MANUAL: file_description -->
Blocks for marking Outlook emails read or unread, moving them between folders, and listing the folders there are. They use the one Microsoft connection AutoGPT has for mail, calendar and files, and personal Outlook.com accounts work too. Many Microsoft 365 organizations need an administrator to approve mail access before anyone can connect.
<!-- END MANUAL -->

## Outlook List Folders

### What it is
List the folders in your Outlook mailbox, with how many messages and unread messages each one holds.

### How it works
<!-- MANUAL: how_it_works -->
The block reads the folders at the top of the mailbox and, unless you turn it off, the folders inside them. Each comes with its full path, its ID, and how many messages and unread messages it holds. It stops at 500 folders and sets `complete` to false.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| include_subfolders | Include folders inside other folders | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| folders | The folders, with their paths and message counts | List[OutlookFolder] |
| complete | False when the mailbox has more than 500 folders and some were left out | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Find a folder**: Look up the path of a folder before moving messages into it.

**Backlog check**: Report which folders have unread messages waiting.
<!-- END MANUAL -->

---

## Outlook Mark Read

### What it is
Mark an Outlook email as read or unread. A workflow that looks for unread messages can use it to handle each one once.

### How it works
<!-- MANUAL: how_it_works -->
The block changes the message's read status and returns what it is now.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| message_id | ID of the message, from Find Outlook Emails | str | Yes |
| read | On marks it as read, off as unread | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message | str |
| is_read | Whether it is now marked as read | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Handle each message once**: Mark a message as read after a workflow has dealt with it, so the next run looking for unread messages skips it.

**Keep it visible**: Mark a message as unread again when it needs a person.
<!-- END MANUAL -->

---

## Outlook Move Email

### What it is
Move an Outlook email to another folder, such as Archive or one of your own. The folder has to exist. Moving it to Deleted Items is the same as deleting it.

### How it works
<!-- MANUAL: how_it_works -->
Name the folder as you see it in Outlook, such as Archive, or give its path, such as `Clients/Smith`. Inbox, Sent Items, Deleted Items, Junk Email, Drafts and Archive work whatever language the mailbox is in. If two folders share a name, the block lists their paths and asks which one you mean. It does not create folders. The message keeps its ID.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| message_id | ID of the message, from Find Outlook Emails | str | Yes |
| folder | Folder to move it to, by name, path or ID, e.g. Archive, Deleted Items or Clients/Smith | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message, which moving does not change | str |
| folder_id | ID of the folder it is now in | str |

### Possible use case
<!-- MANUAL: use_case -->
**File by customer**: Move each message into its customer's folder once it has been answered.

**Clear the Inbox**: Archive newsletters and receipts as they arrive.
<!-- END MANUAL -->

---
