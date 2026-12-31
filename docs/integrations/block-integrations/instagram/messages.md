---
description: Send Instagram direct messages to people who commented or wrote to your account.
layout:
  description:
    visible: false
---

# Instagram Messages
<!-- MANUAL: file_description -->
Send direct messages to people who commented on your Instagram posts and reels.
<!-- END MANUAL -->

## Instagram Send Private Reply

### What it is
Send a direct message to somebody who commented on your Instagram post or reel. Instagram allows one per comment, within 7 days of it.

### How it works
<!-- MANUAL: how_it_works -->
Uses Meta's Private Replies: the message is addressed to the comment, and Instagram delivers it to whoever wrote it. Instagram allows one per comment, within 7 days of it, and up to 750 an hour for each account. It is the only message a workflow can send them: carry on the conversation in Instagram.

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
| recipient_id | The person's Instagram-scoped ID, the comment's `author_id` | str |
| comment_id | ID of the comment, once its private reply was sent, for Reply to Instagram Comment | str |

### Possible use case
<!-- MANUAL: use_case -->
**Deliver a guide**: Send the download link to everybody who comments LEADS on a reel.

**Private follow-up**: Move a complaint in the comments to a private conversation.

**Event sign-up**: Send the registration link to people who ask for it.
<!-- END MANUAL -->

---
