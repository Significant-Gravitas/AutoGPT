---
description: Send Messenger messages from your Facebook Page.
layout:
  description:
    visible: false
---

# Facebook Messages
<!-- MANUAL: file_description -->
Answer people on Messenger as your Facebook Page.
<!-- END MANUAL -->

## Facebook Send Message

### What it is
Send a Messenger message from your Facebook Page to somebody who wrote to it in the last 24 hours. A Page can't write to anyone first. In some places, such as California and Germany, the law may require saying that an answer is automated. Facebook does not allow Messenger between patients and healthcare providers.

### How it works
<!-- MANUAL: how_it_works -->
Sends one text message as your Page. It works for 24 hours after the person's last message; Facebook refuses it after that, except for people who came from an ad, who can have up to 7 days. A Page can't write to anyone first.

The message is sent once. If Facebook doesn't confirm it, the block fails and says to look in Messenger before trying again, because the message may have arrived.

**Facebook's rules.** Where the law requires it, such as in California and Germany, say at the start that the answers are automated; Facebook recommends it everywhere. Stop when somebody asks you to. Don't ask for card or bank details, and don't use Messenger for talks between patients and healthcare providers.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| text | The message, up to 2,000 characters; links are allowed | str | Yes |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |
| person_id | The person's ID, from Get New Messenger Conversations; not their name | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message that was sent | str |
| person_id | The person it was sent to | str |

### Possible use case
<!-- MANUAL: use_case -->
**Answer a Question**: Reply to someone who asked about opening hours.

**Book a Visit**: Send a booking link to a person who asked for a quote.

**Hand Over**: Tell a person that somebody from the team will write back today.
<!-- END MANUAL -->

---

## Facebook Send Private Reply

### What it is
Send a private Messenger message from your Facebook Page to somebody who commented on one of its posts. Facebook allows one per comment, within 7 days of it; anything more has to wait until they answer.

### How it works
<!-- MANUAL: how_it_works -->
Sends a private Messenger message to the person who wrote a comment, with a link to the comment. Facebook allows one per comment, within 7 days of it. Nothing more can be sent until the person answers; then Send Messenger Message works with the `person_id` from this block.

`can_reply_privately` from Get New Facebook Comments says whether Facebook allows it. The message is sent once: if Facebook doesn't confirm it, look in Messenger before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| text | The message, up to 2,000 characters; links are allowed | str | Yes |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |
| comment_id | ID of the comment, from Get New Facebook Comments | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| message_id | ID of the message that was sent | str |
| person_id | The person's ID, for Send Messenger Message once they answer | str |
| comment_id | ID of the comment, once its private reply was sent, for Reply to Facebook Comment | str |

### Possible use case
<!-- MANUAL: use_case -->
**Price Requests**: Send prices privately to people who ask "how much?" under a post.

**Comment to Message**: Send a guide to everybody who comments a certain word.

**Complaints**: Take an unhappy comment to a private conversation.
<!-- END MANUAL -->

---
