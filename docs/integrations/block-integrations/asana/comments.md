---
description: Blocks for commenting on Asana tasks.
layout:
  description:
    visible: false
---

# Asana Comments
<!-- MANUAL: file_description -->
Blocks for commenting on Asana tasks.
<!-- END MANUAL -->

## Asana Add Comment

### What it is
Add a comment to an Asana task. The task's followers are notified.

### How it works
<!-- MANUAL: how_it_works -->
Calls [`POST /tasks/{task_gid}/stories`](https://developers.asana.com/reference/createstoryfortask) with the text as a plain-text comment. The request is sent once and not retried, so a slow reply cannot post the comment twice.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| task_id | The task to comment on | str | Yes |
| text | The comment, as plain text | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| comment_id | The new comment's ID | str |
| comment | The comment | AsanaComment |

### Possible use case
<!-- MANUAL: use_case -->
Post a status note on a task after a workflow has checked on it, such as "Quote received, waiting on sign-off".
<!-- END MANUAL -->

---
