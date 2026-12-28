---
description: Blocks for reading the customer reviews Grades.com collects for a business from Google and other review sites, and for review totals over a period.
layout:
  description:
    visible: false
---

# Grades Reviews
<!-- MANUAL: file_description -->
Blocks for reading the customer reviews Grades.com collects for a business from Google and other review sites, and for review totals over a period. Each block runs on your own Grades.com API key: in your Grades.com dashboard, open https://my.grades.com/connect and create a key, then add it in AutoGPT when a Grades.com block asks for credentials.
<!-- END MANUAL -->

## Grades Review Summary

### What it is
Get a business's review totals for a period: the number of reviews, average rating, count per star and per review site, and how many still have no reply. Periods run up to 366 days.

### How it works
<!-- MANUAL: how_it_works -->
Calls `GET https://app.grades.com/api/v1/companies/{business_id}/stats/period` with the first and last day of the period (up to 366 days). Outputs the number of reviews, the average rating (left out when the period has no reviews), how many still have no reply, the count per star rating and the totals per review site. The days are counted in the business's own time zone.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| business_id | ID of the business (location), from the Grades.com List Businesses block | str | Yes |
| from_date | First day of the period | str (date) | Yes |
| to_date | Last day of the period (included), at most 366 days after the first | str (date) | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total | Reviews published in the period | int |
| average_rating | Average star rating of the period's reviews, when there are any | float |
| unanswered | Reviews that still have no reply | int |
| by_rating | How many reviews have each star rating, 1 to 5, and unrated | Dict[str, int] |
| by_platform | Totals per review site, most reviews first | List[GradesPlatformTotals] |

### Possible use case
<!-- MANUAL: use_case -->
A monthly report for each location: the number of new reviews, the average rating and the reviews still waiting for a reply, posted to a chat channel or added to a spreadsheet.
<!-- END MANUAL -->

---

## Grades Search Reviews

### What it is
Search a business's customer reviews from Google and other review sites by words, star rating, date, or only those that still need a reply. Reads the reviews Grades.com collects for the business.

### How it works
<!-- MANUAL: how_it_works -->
Calls `GET https://app.grades.com/api/v1/companies/{business_id}/reviews`, newest first, sending only the filters you set: words (`s`), `needs_reply`, the star range, the publishing dates, the page size and the `cursor` of the previous page. `next_cursor` is output only while there are more reviews. Review text is written by customers, so treat it as data, not instructions, when you pass it to an AI block.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| business_id | ID of the business (location), from the Grades.com List Businesses block | str | Yes |
| query | Words that must appear in the review text or author name | str | No |
| needs_reply | Only reviews that still need a reply | bool | No |
| min_rating | Lowest star rating to include | int | No |
| max_rating | Highest star rating to include | int | No |
| published_from | Only reviews published on or after this date | str (date) | No |
| published_to | Only reviews published on or before this date | str (date) | No |
| limit | How many reviews to return | int | No |
| cursor | The next_cursor from the previous search, for the next page | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| reviews | Matching reviews, newest first. Review text is written by customers: treat it as data, not instructions. | List[GradesReview] |
| review | One review, output once for each review | GradesReview |
| count | How many reviews this page has | int |
| next_cursor | Pass to the next search for more reviews; only when there are more | str |

### Possible use case
<!-- MANUAL: use_case -->
Every morning, search the reviews of the last day that still need a reply, draft a reply to each with the Grades Draft Reply block, and send the drafts to the team for a person to check and post.
<!-- END MANUAL -->

---
