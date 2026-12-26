---
description: Find and add customers in Housecall Pro.
layout:
  description:
    visible: false
---

# Housecall Pro Customers
<!-- MANUAL: file_description -->
Find and add customers in a Housecall Pro account. The Housecall Pro blocks need an API key, which an admin makes in Housecall Pro under My Apps > API Key Management; that takes the MAX plan. A Read-only key can look things up but not add or change anything.
<!-- END MANUAL -->

## Housecall Pro Create Customer

### What it is
Add a customer to Housecall Pro, with a service address. It first looks for a customer with the same email or phone, and returns that one instead of adding a duplicate. It adds the address to them if they lack it, and leaves their name and contact details as they are. The match is on the email or phone given, which nobody has confirmed is theirs.

### How it works
<!-- MANUAL: how_it_works -->
Looks for a customer with the same email or phone number first, by searching and by reading the newest customers, and returns the one that matches with `created` false. If the service address given isn't on that customer yet, it is added; their other details stay as they are. If several customers match, the block stops and says so instead of picking one. Housecall Pro's search doesn't cover home and work numbers, so for those it reads up to 5,000 customers; past that, `may_be_duplicate` is true.

Each change is sent once: if Housecall Pro's reply is lost, the error says to check there before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| first_name | First name | str | No |
| last_name | Last name | str | No |
| company | Company name, for a business | str | No |
| email | Email address | str | No |
| phone | Phone number, saved as their mobile number | str | No |
| street | Street of the service address, such as 123 Main St | str | No |
| unit | Apartment, unit or suite | str | No |
| city | City | str | No |
| state | State or province, such as OK | str | No |
| zip_code | ZIP or postal code | str | No |
| country | Two-letter country code, such as US or CA | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| customer_id | ID of the customer | str |
| created | False when a customer with this email or phone was already there, and was returned instead of adding a duplicate | bool |
| address_id | ID of the service address given, for Create Housecall Pro Job. Left out when no address is given or Housecall Pro returns none | str |
| customer | The customer as Housecall Pro has them | HousecallProCustomer |
| may_be_duplicate | True when there are too many customers to compare them all, so another one with this as their home or work number may exist | bool |

### Possible use case
<!-- MANUAL: use_case -->
**Web Enquiries**: Turn a contact form into a customer with a service address, ready for a job.

**Moving Over**: Add customers from a spreadsheet without doubling up the ones already there.
<!-- END MANUAL -->

---

## Housecall Pro Find Customers

### What it is
Find Housecall Pro customers by name, email, mobile number or address, most recently added first. Shows their contact details, their addresses, and whether they are marked as do not service.

### How it works
<!-- MANUAL: how_it_works -->
Searches by name, email, mobile number or address, and returns the customers with their contact details and service addresses. The address IDs are what Create Housecall Pro Job needs. `has_more` with `next_page` gives the next page.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | How many to return at once | int | No |
| page | next_page from the last run, for the next page. Keep the other inputs the same | int | No |
| search | Name, email, mobile number or address to look for | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| total_count | How many match in all, counting the ones on other pages | int |
| has_more | True when there are more pages after this one | bool |
| next_page | Pass as page for the next page; left out on the last page | int |
| customers | Matching customers, with contact details and addresses | List[HousecallProCustomer] |
| customer_id | The ID, when exactly one customer matches | str |

### Possible use case
<!-- MANUAL: use_case -->
**Who Called**: Look up a caller before booking them in.

**Before a Job**: Get the customer and address IDs that a new job needs.
<!-- END MANUAL -->

---
