---
description: List the posts and reels of an Instagram business or creator account.
layout:
  description:
    visible: false
---

# Instagram Media
<!-- MANUAL: file_description -->
List the posts and reels of an Instagram business or creator account.
<!-- END MANUAL -->

## Instagram List Media

### What it is
List the recent posts and reels of your Instagram business or creator account, with each one's ID, caption, link, time and comment count.

### How it works
<!-- MANUAL: how_it_works -->
Reads the connected account's media from Instagram, newest first, 100 at a time. Instagram can't filter by type, so `kind` is applied to what comes back, and a run looks through at most the 2,000 newest. If the limit or that ceiling is reached with more left, `has_more` is true.

The connection has to be a professional account (business or creator). `like_count` is left out when the account hides its like counts.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| kind | posts: photos, videos and carousels in the feed; reels: reels only; all: both | "all" \| "posts" \| "reels" | No |
| limit | Most posts and reels to return | int | No |
| account | Handle of the account to use, such as @mapleflorist. Only needed when your connection covers more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| media | The account's posts and reels, newest first | List[InstagramMedia] |
| media_id | The ID of each one in turn, for Get Instagram Comments | str |
| has_more | True when there may be older ones. Raise limit, up to 500; anything older than the 2,000 newest can't be reached | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Comment campaigns**: Pass each reel's ID to Get Instagram Comments to look for a keyword.

**Content calendar**: Write captions, links and dates to a spreadsheet each week.

**Engagement report**: Compare likes and comments across recent posts.
<!-- END MANUAL -->

---
