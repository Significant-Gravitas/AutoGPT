---
description: Blocks for finding and adding the customers of a Square business.
layout:
  description:
    visible: false
---

# Square Customers
<!-- MANUAL: file_description -->
Blocks for finding and adding the customers of a Square business. Each block works on the Square account a seller connected through Square's sign-in; self-hosted AutoGPT needs a Square app's `SQUARE_CLIENT_ID` and `SQUARE_CLIENT_SECRET` (see the backend's `.env.default`), or the blocks stay disabled.
<!-- END MANUAL -->

## Square Create Customer

### What it is
Add a customer to Square. It first looks for one with the same email or phone, and returns that one, unchanged, instead of adding a duplicate.

### How it works
<!-- MANUAL: how_it_works -->
Needs an email or phone number. It first searches Square for a customer with the same email (ignoring case) or phone number (with or without the country code). The one customer with both is taken, or else the only one with either, and is returned with `created` false and their record unchanged; `not_saved` names any detail you gave that differs from it. If several customers fit, the block stops without changing anything. Square can take a minute or so to list a new customer, so two runs close together could each find nobody: both send Square the same idempotency key for the same email (or phone, when there is no email) within a clock hour. Square then returns the first customer instead of adding a second or, if the other details differ, refuses, and the error says to run it again in a minute. Two runs on either side of the hour are the exception, as are two that share only a phone when either has an email. If Square does not answer, the request is repeated under the same key, and if it never answers, the error says to check Square first.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| first_name | First name | str | No |
| last_name | Last name | str | No |
| company_name | Company name | str | No |
| email | Email address; Square needs one to email them an invoice | str | No |
| phone | Phone number | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| customer_id | ID of the customer | str |
| created | False when a customer with this email or phone already existed and was returned instead of adding a duplicate. Two runs within seconds of each other can both say true for one customer | bool |
| customer | The customer in Square | SquareCustomer |
| not_saved | For an existing customer, the details given that differ from their record, which was left as it is, e.g. 'phone'. If it has 'email', Square sends invoices to the address already on record | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**New Booking**: Add someone who books by phone, without a second record if they have been in before.

**Website Enquiries**: Turn contact form submissions into Square customers.

**Before an Invoice**: Make sure a customer exists, and get their ID, before billing them.
<!-- END MANUAL -->

---

## Square Find Customers

### What it is
Find a Square business's customers by name, email or phone, or list them all. A customer added in the last minute may not show up yet.

### How it works
<!-- MANUAL: how_it_works -->
Searches Square by email or phone, and matches names itself because Square's API can't: every word of `name` has to appear in the person's name, company or nickname. Everything given must match. A whole email address is matched exactly, ignoring case; part of one, or some digits of a phone number, matches loosely. For a longer phone number its last nine digits are searched, so the country code can be left out or included. A name search reads up to 20 pages of 100 customers in a run; if `has_more` is true, run it again with `next_cursor` to keep looking, even when nothing has been found yet. `customer_id` is set only when exactly one customer matches. A customer added in the last minute may not be found yet.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same, and use it within five minutes | str | No |
| name | All or part of a person's or company's name. Square can't search by name, so each run looks through up to 2,000 customers. While has_more is true there may be more matches, even if none came back: run it again with next_cursor | str | No |
| email | All or part of an email | str | No |
| phone | A phone number, or some of its digits in a row | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| customers | Customers matching everything given | List[SquareCustomer] |
| customer_id | The ID when exactly one customer matches | str |

### Possible use case
<!-- MANUAL: use_case -->
**Who Is Calling**: Look up a caller by phone number before answering their question.

**Bill the Right Person**: Get the customer ID an invoice needs from a name or email.

**Tidy Up**: List customers to spot ones with no email address.
<!-- END MANUAL -->

---
