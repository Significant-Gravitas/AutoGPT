---
description: Send Instagram direct messages to people who commented or wrote to your account.
layout:
  description:
    visible: false
---

# Instagram Messages
<!-- MANUAL: file_description -->
Send Instagram direct messages to people who commented or wrote to your account.
<!-- END MANUAL -->

## Instagram Send Direct Message

### What it is
Send an Instagram direct message to somebody who messaged your account in the last 24 hours. Instagram does not let a business message anyone first; to answer a comment, use Send Instagram Private Reply.

### How it works
<!-- MANUAL: how_it_works -->
Sends a message to a person by their Instagram-scoped ID, which Send Instagram Private Reply gives as `recipient_id`; a username doesn't work. Instagram accepts it only within 24 hours of that person's last message to your account. Outside that window the block fails and says so.

A message can be up to 1,000 bytes; emoji and accented letters count as more than one. It is sent once: if Instagram's answer is lost, the error says to check Instagram before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| recipient_id | The person's Instagram-scoped ID, from Send Instagram Private Reply; not their username | str | Yes |
| text | The message, up to 1,000 bytes; links are allowed | str | Yes |
| account | Handle of the account to use, such as @mapleflorist. Only needed when your connection covers more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message that was sent | str |
| recipient_id | The person it was sent to | str |

### Possible use case
<!-- MANUAL: use_case -->
**Answer a reply**: Continue the conversation after somebody answers a private reply.

**Qualify a lead**: Ask a follow-up question before handing over to sales.

**Support**: Send an order update to a customer who wrote in today.
<!-- END MANUAL -->

---

## Instagram Send Private Reply

### What it is
Send a direct message to somebody who commented on your Instagram post or reel. Instagram allows one per comment, within 7 days of it; anything more has to wait until they answer.

### How it works
<!-- MANUAL: how_it_works -->
Uses Meta's Private Replies: the message is addressed to the comment, and Instagram delivers it to whoever wrote it. Instagram allows one per comment, within 7 days of it, and up to 750 an hour for each account. A second message has to wait until the person answers.

A message can be up to 1,000 bytes; emoji and accented letters count as more than one. It is sent once: if Instagram's answer is lost, the error says to check Instagram before trying again. `comment_id` comes out only after the message was sent, so connect it to Reply to Instagram Comment to confirm in public.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| comment_id | ID of the comment, from Get Instagram Comments | str | Yes |
| text | The message, up to 1,000 bytes; links are allowed | str | Yes |
| account | Handle of the account to use, such as @mapleflorist. Only needed when your connection covers more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message that was sent | str |
| recipient_id | The person's Instagram-scoped ID, for Send Instagram Direct Message once they answer | str |
| comment_id | ID of the comment, once its private reply was sent, for Reply to Instagram Comment | str |

### Possible use case
<!-- MANUAL: use_case -->
**Deliver a guide**: Send the download link to everybody who comments LEADS on a reel.

**Private follow-up**: Move a complaint in the comments to a private conversation.

**Event sign-up**: Send the registration link to people who ask for it.
<!-- END MANUAL -->

---
