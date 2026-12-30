---
description: Read new comments on your Facebook Page's posts.
layout:
  description:
    visible: false
---

# Facebook Comments
<!-- MANUAL: file_description -->
See what people write under your Facebook Page's posts.
<!-- END MANUAL -->

## Facebook Get New Comments

### What it is
Get the comments people wrote on your Facebook Page's posts since the last check, with who wrote each one and on which post.

### How it works
<!-- MANUAL: how_it_works -->
Looks at the Page's newest posts, or at one post, and returns the comments and replies people wrote since the last check, oldest first. Your Page's own comments are left out.

A comment on a post older than the newest `posts_to_check` is not found. The posts behind ads may not be among a Page's own posts; use `post_id` to check one.

Save `checkpoint` with Persist Information in a step that runs after the comments are handled, and give it to the next check. Until it is saved the same comments come again, so a run that stops halfway loses none. Pass the `comment_id`s it did handle as `handled_ids` to leave them out. The very first check has no checkpoint: it looks back `first_check_hours` from the moment it runs, so if that run stops, a comment at the far end of that time can be missed by the next one. Set `first_check_hours` a little longer than you need.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| checkpoint | The `checkpoint` that the last check returned. Empty on the first one | str | No |
| limit | Most to return at once. The rest come with the next check | int | No |
| first_check_hours | How many hours back to look when there is no checkpoint | int | No |
| handled_ids | The `lead_id`, `comment_id` or `message_id` of each one that was handled already, to leave it out. For a run that stopped before it could save its checkpoint | List[str] | No |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |
| post_id | ID of one post, such as an ad's. Empty covers the Page's newest posts | str | No |
| posts_to_check | How many of the Page's newest posts to look at. A new comment on an older post is not found | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| checkpoint | Where this check ended. Save it once everything it returned is handled, and give it to the next check. Until then the same ones come again | str |
| has_more | True when the limit left some out. Check again with the new checkpoint to get them | bool |
| comments | New comments and replies, oldest first, without your Page's own | List[FacebookComment] |
| comment | Each comment in turn | FacebookComment |
| comment_id | The ID of each one in turn, to reply to it or hide it | str |

### Possible use case
<!-- MANUAL: use_case -->
**Find Leads**: Answer everybody who asks about price or availability.

**Keep Watch**: Tell the owner about complaints as they come in.

**Tidy Up**: Hide spam under your posts.
<!-- END MANUAL -->

---
