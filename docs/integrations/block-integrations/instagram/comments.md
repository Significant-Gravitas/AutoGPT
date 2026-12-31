---
description: Read the comments on your Instagram posts and reels, and answer them in public.
layout:
  description:
    visible: false
---

# Instagram Comments
<!-- MANUAL: file_description -->
Read the comments on your Instagram posts and reels, and answer them in public.
<!-- END MANUAL -->

## Instagram Get Media Comments

### What it is
Get the comments on one of your Instagram posts or reels, with who wrote each one and when. Can return only comments containing a keyword, such as LEADS or INBOX.

### How it works
<!-- MANUAL: how_it_works -->
Reads the top-level comments on one post or reel, newest first, 50 at a time; replies under a comment are not included. Instagram can't search or filter comments, so `keywords` and `posted_after` are applied to what comes back. A run looks through at most the 1,000 newest, and `has_more` is true if older ones were left unread.

A keyword matches as a whole word in any case or letter style: `LEADS` finds "leads please!", "#Leads" and "𝐋𝐄𝐀𝐃𝐒", but not "misleads". Next to Chinese, Japanese, Korean, Thai, Lao, Burmese or Khmer letters it matches without a space, as in "LEADS요".

For a scheduled check, save the newest comment's `timestamp` with Persist Information, and read it back with Retrieve Information as the next run's `posted_after`. Set `limit` to 1,000 for this, the most a run can reach, and check a busy post often enough that fewer arrive in between: when `has_more` is still true, the oldest were missed. Don't run the same period again to catch up, as every run starts from the newest comment and would answer the same people twice. A comment posted in the same second as the saved one, but after the run read the list, is not picked up.

The saved time moves on even when an answer fails, and the next run then leaves that comment out. Before saving the time, save the `comment_id` of each one that failed, for a retry or to answer by hand. Keep those whose error says to check Instagram apart: the message may have arrived, so look before trying again.

Your account's own comments are left out unless you ask for them, so that a pinned "Comment LEADS below" doesn't get a reply. Each match is also given one at a time as `comment` and `comment_id`, which run the next block once per comment.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| media_id | ID of the post or reel, from List Instagram Posts and Reels | str | Yes |
| keywords | Only comments with at least one of these words or phrases, in capitals or not, e.g. LEADS. Empty returns every comment | List[str] | No |
| posted_after | Only comments posted after this time, such as the last check; UTC unless it names a time zone | str (date-time) | No |
| include_own_comments | Also return your account's own comments, such as a pinned 'Comment LEADS below' | bool | No |
| limit | Most comments to return | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| comments | Matching comments, newest first; replies under a comment are not included | List[InstagramComment] |
| comment | Each matching comment in turn | InstagramComment |
| comment_id | The ID of each one in turn, for Send Instagram Private Reply | str |
| has_more | True when older comments may match too. A higher limit gives these same comments again with the older ones, so don't act on them twice. The 1,000 newest can be reached | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Comment-to-DM**: Find everybody who wrote LEADS and send each one the link with Send Instagram Private Reply.

**Scheduled check**: Run every few minutes with `limit` at 1,000 and `posted_after` at the newest comment's time from the last run, to handle only new comments.

**Feedback digest**: Summarize what people said about a launch.
<!-- END MANUAL -->

---

## Instagram Reply To Comment

### What it is
Post a public reply under a comment on one of your Instagram posts or reels, such as 'Sent! Check your DMs'. Hidden comments can't be replied to.

### How it works
<!-- MANUAL: how_it_works -->
Posts the text under the comment, where everybody can read it. Answering a reply adds yours to the same thread. Instagram doesn't allow replies to hidden comments or to comments on a live video.

It is sent once: if Instagram's answer is lost, the error says to check Instagram before trying again. `comment_id` comes out only after the reply was posted.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| comment_id | ID of the comment, from Get Instagram Comments | str | Yes |
| text | The reply, which everybody can read | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| reply_id | ID of the new reply | str |
| comment_id | ID of the comment it answers | str |

### Possible use case
<!-- MANUAL: use_case -->
**Confirm a DM**: Reply "Sent! Check your DMs" after Send Instagram Private Reply.

**Answer questions**: Reply to common questions about opening hours or shipping.

**Thank people**: Thank customers who leave a kind comment.
<!-- END MANUAL -->

---
