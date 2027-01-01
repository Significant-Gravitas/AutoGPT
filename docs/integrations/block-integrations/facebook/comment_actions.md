---
description: Reply to a comment on your Facebook Page, or hide it.
layout:
  description:
    visible: false
---

# Facebook Comment Actions
<!-- MANUAL: file_description -->
Answer comments in public as your Facebook Page, and hide the ones that don't belong.
<!-- END MANUAL -->

## Facebook Hide Comment

### What it is
Hide a comment on one of your Facebook Page's posts, or show it again. The person who wrote it is not told. It is not deleted.

### How it works
<!-- MANUAL: how_it_works -->
Hides a comment from the public, or shows it again with `hide` turned off. Nothing is deleted. The request is sent once; if Facebook doesn't confirm it, look at the post before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| comment_id | ID of the comment, from Get New Facebook Comments | str | Yes |
| hide | Turn off to show a hidden comment again | bool | No |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| comment_id | ID of the comment | str |
| hidden | Whether it is hidden now | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Spam**: Hide comments that advertise something else.

**Personal Details**: Hide a comment in which a customer posted a phone number, then answer privately.

**Undo**: Show a comment again that was hidden by mistake.
<!-- END MANUAL -->

---

## Facebook Reply To Comment

### What it is
Post a public reply, as your Facebook Page, under a comment on one of its posts. Everybody who sees the post can read it.

### How it works
<!-- MANUAL: how_it_works -->
Posts a reply under the comment as your Page. Everybody who can see the post can read it. The reply is posted once; if Facebook doesn't confirm it, look at the post before trying again, because it may be there.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| comment_id | ID of the comment, from Get New Facebook Comments | str | Yes |
| text | The reply, which everybody can read | str | Yes |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| reply_id | ID of the new reply | str |
| comment_id | ID of the comment it answers | str |

### Possible use case
<!-- MANUAL: use_case -->
**Answer Questions**: Tell people when you open or whether something is in stock.

**Point to Messenger**: Say that a private message with the details is on its way.

**Say Thanks**: Thank customers for a kind word.
<!-- END MANUAL -->

---
