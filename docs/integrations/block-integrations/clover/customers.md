---
description: Find and add the customers of a Clover business.
layout:
  description:
    visible: false
---

# Clover Customers
<!-- MANUAL: file_description -->
Find and add the customers of a Clover business.
<!-- END MANUAL -->

## Clover Create Customer

### What it is
Add a customer to Clover. It first looks for one with the same email or phone, and returns that one, unchanged, instead of adding a duplicate. Two runs at the same moment can still add the customer twice.

### How it works
<!-- MANUAL: how_it_works -->
Needs an email or phone number. With both, it first asks Clover for the email, and a single customer who also has the phone number is the one. Otherwise it compares what is given with all the customers the business has, ignoring how a phone number is written, and returns the one that matches with `created` false and their record unchanged. A phone number without a country code is taken to be from a country in the business's Clover region, such as the US or Canada. If several match, it stops and says so instead of picking one.

Above 10,000 customers it can't compare them all, so it falls back to Clover's own search and sets `may_be_duplicate`, for a match it found as well. `not_saved` lists any detail given that isn't on the record. The customer is added once: if Clover's reply is lost, the error says to check Clover before trying again. The output can be an existing customer's record, so don't show it to someone who only filled in a form.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| first_name | First name | str | No |
| last_name | Last name | str | No |
| company_name | The customer's company, if any | str | No |
| email | Email address | str | No |
| phone | Phone number | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| customer_id | ID of the customer | str |
| created | False when a customer with this email or phone already existed and was returned instead of adding a duplicate | bool |
| customer | The customer in Clover | CloverCustomer |
| not_saved | The details given that are not on the customer's record, e.g. 'phone'. An existing customer's record is left as it is | List[str] |
| may_be_duplicate | True when the business has too many customers to compare them all, so another one with this email or phone may exist. False for one found by both | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Loyalty Sign-Ups**: Add people from a web form to Clover, without a second record for regulars.

**Catering Enquiries**: Save a new enquiry as a customer, with their company.
<!-- END MANUAL -->

---

## Clover Find Customers

### What it is
Find a Clover business's customers by name, email or phone, or list them all. A search looks through 4,000 customers at a time: if it finds nobody but has_more is true, run it again with next_cursor.

### How it works
<!-- MANUAL: how_it_works -->
Clover matches a phone number only as it was typed in, and names not at all, so this block reads the customers and compares them itself. Give part of a name, email or phone number, or nothing to list everyone. When exactly one customer fits, their ID is in `customer_id`. `has_more` means there are more to look through, even if this page is empty: run it again with `next_cursor` as `cursor` and the other inputs the same.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| cursor | next_cursor from the last run, for the next page. Keep the other inputs the same | str | No |
| name | All or part of a person's or company's name | str | No |
| email | All or part of an email | str | No |
| phone | A phone number, or some of its digits in a row | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there may be more to look through, even if this page is empty | bool |
| next_cursor | Pass as cursor for the next page; left out on the last page | str |
| customers | Customers matching everything given | List[CloverCustomer] |
| customer_id | The ID when exactly one customer matches | str |

### Possible use case
<!-- MANUAL: use_case -->
**Who Called**: Look up a caller by phone number.

**Mailing List**: Export customers who have an email address.
<!-- END MANUAL -->

---
