---
description: Blocks for asking customers for a review with a business's Grades.com review request campaign.
layout:
  description:
    visible: false
---

# Grades Review Requests
<!-- MANUAL: file_description -->
Blocks for asking customers for a review with a business's Grades.com review request campaign. A run sends a real email to a real customer. Each block runs on your own Grades.com API key: in your Grades.com dashboard, open https://my.grades.com/connect and create a key, then add it in AutoGPT when a Grades.com block asks for credentials.
<!-- END MANUAL -->

## Grades Send Review Request

### What it is
Email one real customer of a business a request to leave a review. It uses the business's Grades.com review request campaign. Ask every customer the same way: never only the happy ones, and never offer anything in return for a review.

### How it works
<!-- MANUAL: how_it_works -->
Calls `POST https://app.grades.com/api/v1/companies/{business_id}/review-requests` with the customer's email address, name and an optional reference such as an order or job number. Grades.com sends the request by email with the business's campaign, after the delay you set. A request whose reference was already used is not sent again, and `existing` says so. When Grades.com holds a request instead of sending it, `note` says why. The block sends email only, because a text message needs the customer's recorded consent. The request is sent once and never retried on its own.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| business_id | ID of the business (location), from the Grades.com List Businesses block | str | Yes |
| email | Email address of the customer | str | Yes |
| name | Name of the customer, used in the greeting | str | No |
| external_ref | A stable reference such as an order or job number. A request with the same reference is never sent twice. | str | No |
| delay_minutes | Minutes to wait before sending, up to 30 days | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| request_id | ID of the review request | str |
| status | Status of the request, such as pending or sent | str |
| existing | True when a request with this reference already exists, so no new request was created | bool |
| note | Why the request waits instead of going out, when it does | str |

### Possible use case
<!-- MANUAL: use_case -->
When a job is marked done in a field-service app, or an order is delivered in a store, send that customer a review request with the job or order number as the reference. Ask every customer the same way; never pick only happy customers and never offer anything in return for a review.
<!-- END MANUAL -->

---
