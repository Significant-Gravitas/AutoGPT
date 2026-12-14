---
description: Read a business's Google reviews with their ratings and replies, and post the business's public reply.
layout:
  description:
    visible: false
---

# Google Business Profile Reviews
<!-- MANUAL: file_description -->
Blocks for a business's Google reviews: read them with their ratings and replies, and post the business's public reply. The blocks sign in with Google and ask for permission to manage your Business Profile; the account must be an owner or manager of the business on Google.
<!-- END MANUAL -->

## Google Business Profile List Reviews

### What it is
Lists the Google reviews of a business on Search and Maps: each reviewer, star rating, comment and the business's reply, plus the average rating and review count. Can list only unanswered reviews.

### How it works
<!-- MANUAL: how_it_works -->
Reads the location's reviews through Google's My Business API, newest first or by rating, and returns each reviewer's name, a star rating from 1 to 5, the comment and any reply, plus the location's average rating and review count. With unanswered only, it reads on until it has enough reviews without a reply. Google shows reviews only for verified locations.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| location | The location, from List Google Business Profile Locations (accounts/…/locations/…). Leave blank when the account manages only one | str | No |
| max_reviews | Most reviews to return | int | No |
| sort_by | Newest first, or by star rating | "newest" \| "highest" \| "lowest" | No |
| unanswered_only | Only reviews the business hasn't replied to | bool | No |
| page_token | Token from a previous run, to read on from there | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| reviews | The reviews | List[BusinessReview] |
| review | Each review | BusinessReview |
| average_rating | The location's average rating across all its reviews | float |
| total_reviews | How many reviews it has in all | int |
| next_page_token | Token for the reviews after these; only sent when there are more | str |

### Possible use case
<!-- MANUAL: use_case -->
**Weekly Review Digest**: Summarize the week's reviews and the themes customers mention.

**Reply Queue**: Pull the reviews nobody has answered and draft a reply to each.

**Rating Alerts**: Flag new one- and two-star reviews so someone can respond the same day.
<!-- END MANUAL -->

---

## Google Business Profile Reply To Review

### What it is
Posts the business's public reply to a Google review, or replaces the reply already there. Everyone who reads the review sees it, and the reviewer is told.

### How it works
<!-- MANUAL: how_it_works -->
Saves the business's reply to a review with Google's My Business API. A new reply replaces any reply already there. The reply is public and Google tells the reviewer about it. Replies can be up to 4,096 bytes long. Pass the review's name from List Google Business Profile Reviews, or its bare ID together with the location.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| review | The review's name from List Google Business Profile Reviews | str | Yes |
| reply | The public reply; it replaces any reply already there | str | Yes |
| location | The location, only needed when review is a bare review ID | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| review | The review's name | str |
| reply | The reply as Google saved it | str |
| replied_at | When the reply was saved (RFC 3339) | str |

### Possible use case
<!-- MANUAL: use_case -->
**Thank Happy Customers**: Reply to five-star reviews with a personal thank-you.

**Answer Complaints**: Reply publicly to a complaint and invite the customer to get in touch.

**Correct a Reply**: Replace an earlier reply that had a mistake in it.
<!-- END MANUAL -->

---
