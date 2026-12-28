---
description: Blocks for drafting replies to a business's reviews with Grades.com AI.
layout:
  description:
    visible: false
---

# Grades Replies
<!-- MANUAL: file_description -->
Blocks for drafting replies to a business's reviews with Grades.com AI. Drafts are only returned to the workflow: nothing is saved or posted to a review site. Each block runs on your own Grades.com API key: in your Grades.com dashboard, open https://my.grades.com/connect and create a key, then add it in AutoGPT when a Grades.com block asks for credentials.
<!-- END MANUAL -->

## Grades Draft Reply

### What it is
Write a suggested reply to one review in the business's own voice. It only returns text: nothing is saved or posted. Each run uses one AI draft of the business's Grades.com plan for the month.

### How it works
<!-- MANUAL: how_it_works -->
Calls `POST https://app.grades.com/api/v1/companies/{business_id}/reviews/{review_id}/reply-draft`, with your instructions when you give any. Grades.com writes the draft in the tone and language the business set. `needs_review` is true when a person should check the draft before it is used. Each run uses one AI draft of the business's monthly allowance, and a draft that is not ready yet is reported as an error rather than an empty reply.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| business_id | ID of the business (location), from the Grades.com List Businesses block | str | Yes |
| review_id | ID of the review, from the Grades.com Search Reviews block | str | Yes |
| instructions | Optional wishes for the reply, such as what to mention or avoid | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| draft | The suggested reply. Nothing is saved or posted. | str |
| needs_review | True when a person should check the draft before using it | bool |
| remaining_this_month | AI drafts left on the business's plan this month | int |

### Possible use case
<!-- MANUAL: use_case -->
Draft replies to every review that still needs one and send them to the owner by email for approval, so replies go out faster without anything being posted automatically.
<!-- END MANUAL -->

---
