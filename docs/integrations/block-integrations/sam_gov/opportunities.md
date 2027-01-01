---
description: Blocks for finding federal contract opportunities on SAM.gov.
layout:
  description:
    visible: false
---

# Sam Gov Opportunities
<!-- MANUAL: file_description -->
Blocks for finding federal contract opportunities on SAM.gov. Each block runs on your own SAM.gov public API key: sign in at sam.gov, open Account Details from your profile, and reveal the Public API Key with the one-time code SAM.gov emails you. A key without a SAM.gov role allows 10 requests a day and one with a role allows 1,000, and SAM.gov asks for keys to be renewed every 90 days.
<!-- END MANUAL -->

## Sam Gov Search Opportunities

### What it is
Find federal contract opportunities on SAM.gov by posting date, NAICS industry code, state or small-business set-aside.

### How it works
<!-- MANUAL: how_it_works -->
Calls the SAM.gov Get Opportunities Public API (`/opportunities/v2/search`) with the posting date range, which SAM.gov requires and limits to one year, plus whichever filters are set: NAICS code, place-of-performance state, one set-aside code, title words, procurement type and solicitation number. Each notice comes back with its title, agency, notice type, posting date, response deadline, NAICS code, set-aside and a link to the notice on sam.gov.

Every run is one request against the key's daily limit. SAM.gov reads the page as a page index, so `next_page` is the zero-based page to ask for next with the same filters and page size. Invalid filters are refused before any request is made, and a rejected key, a used-up daily limit or an unreadable answer stops the block with an error rather than returning an empty list.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| posted_from | First posting date in YYYY-MM-DD format | str (date) | Yes |
| posted_to | Last posting date in YYYY-MM-DD format, within one year of the start | str (date) | Yes |
| naics | NAICS industry code for your trade, for example 238220 for plumbing and HVAC | str | No |
| state | Two-letter state code for the place of performance, for example TX | str | No |
| set_aside | Only notices set aside for this group. SBA is a total small business set-aside, 8A the 8(a) program, HZC HUBZone, SDVOSBC service-disabled veteran-owned and WOSB women-owned small business. | "" \| "SBA" \| "SBP" \| "8A" \| "8AN" \| "HZC" \| "HZS" \| "SDVOSBC" \| "SDVOSBS" \| "WOSB" \| "WOSBSS" \| "EDWOSB" \| "EDWOSBSS" \| "LAS" \| "IEE" \| "ISBEE" \| "BICiv" \| "VSA" \| "VSS" | No |
| title | Words in the notice title | str | No |
| notice_type | Procurement type code. Use o for solicitations, k for combined synopsis/solicitations, p for presolicitations or r for sources sought. | "" \| "o" \| "k" \| "p" \| "r" \| "a" \| "s" \| "u" \| "g" \| "i" | No |
| solicitation_number | Solicitation number to look up | str | No |
| page_size | Notices per page. Each page is one request against the key's daily limit. | int | No |
| page | Zero-based page number from the previous search's next_page | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| notices | Matching notices, with response deadlines and links to SAM.gov | List[Opportunity] |
| total_records | Matches across all pages | int |
| next_page | Next page when more notices are available. Keep the same filters and page size. | int |

### Possible use case
<!-- MANUAL: use_case -->
A plumbing and HVAC contractor in Texas runs the block every morning for yesterday's notices (the same date as both first and last posting date) under NAICS 238220 in TX with the SBA set-aside, and sends those solicitations and their response deadlines to the team's inbox so nobody misses a bid window.
<!-- END MANUAL -->

---
