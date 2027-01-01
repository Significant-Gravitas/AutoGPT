---
description: Find CallRail calls and look at one in detail.
layout:
  description:
    visible: false
---

# CallRail Calls
<!-- MANUAL: file_description -->
Find the calls CallRail tracked, with the marketing behind each. The CallRail blocks need an API key, made in CallRail under Integrations > Data Access > API Keys. The key sees what the person who made it can see, and needs Allow Writes turned on before it can change anything.
<!-- END MANUAL -->

## CallRail Find Calls

### What it is
Find the calls a business got or made in a period, by company, tracker, marketing source or whether anyone answered. Newest first, so a call that comes in between two pages can show up twice.

### How it works
<!-- MANUAL: how_it_works -->
Lists a period's calls, newest first, with the caller, length, source, campaign, tags, lead status and value. They can be narrowed by company, tracker, source, lead status or tag, and to answered, missed or voicemail; missed includes the calls that left a voicemail. Days follow the time zone set in CallRail for the person who made the key, unless another is given, and the last day counts whole.

CallRail can't filter by source itself, so for that the block looks through up to 2,500 calls per run, for up to two minutes. `has_more` says when there is more. A page is the same `page_size` calls whether or not a source is given; with one, a run can go through several of them, and `next_page` is the first one it didn't look at. If the key reaches several CallRail accounts, the run stops and lists them, so the right one can be put in `account`.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| page_size | About how many to return at once | int | No |
| page | next_page from the last run. Keep the other inputs the same | int | No |
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| period | Days to cover. recent is the past week with today; last_7_days and last_30_days leave today out. Not used when start_date is given | "recent" \| "today" \| "yesterday" \| "last_7_days" \| "last_30_days" \| "this_month" \| "last_month" \| "this_year" \| "last_year" | No |
| start_date | First day to include, instead of a period. CallRail keeps calls and forms for 25 months | str (date) | No |
| end_date | Last day to include, all of it. Empty means up to now | str (date) | No |
| time_zone | Time zone the days are in, e.g. America/Chicago. Empty uses the one set in CallRail for the person who made the API key | str | No |
| direction | inbound is customers calling you | "any" \| "inbound" \| "outbound" | No |
| min_duration_seconds | Only calls at least this long | int | No |
| company_id | Only this company's calls, by ID from Find CallRail Companies | str | No |
| tracker_id | Only calls to this tracker, by ID from Find CallRail Trackers | str | No |
| answer_status | missed is every call nobody picked up, with the ones that left a voicemail; voicemail is only those | "any" \| "answered" \| "missed" \| "voicemail" | No |
| source | Only calls whose marketing source has these words in it, e.g. Google Ads. A run can then return up to twice page_size | str | No |
| search | Words CallRail looks for in the caller's name and number, the note, the source and the phone numbers | str | No |
| lead_status | How the caller was scored; good_lead also finds later calls from a caller already marked as one | "any" \| "good_lead" \| "not_a_lead" \| "not_scored" | No |
| tags | Only calls with any of these tags | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| has_more | True when there is more to look through, even if this page is empty | bool |
| next_page | Pass as page for the next one; left out on the last page | int |
| calls | Calls, newest first, with caller, source, lead status and value | List[CallRailCall] |

### Possible use case
<!-- MANUAL: use_case -->
**Missed Calls**: Send the front desk a list of today's missed calls to ring back.

**Lead Review**: Go over last week's calls that nobody has scored.
<!-- END MANUAL -->

---

## CallRail Get Call

### What it is
Get one CallRail call: who called, what marketing brought them, how it was scored, and optionally its transcript and a link to the recording.

### How it works
<!-- MANUAL: how_it_works -->
Reads one call by ID with all its details. The transcript and the recording link are left out unless asked for. Transcripts need CallRail's Premium Conversation Intelligence plan. A recording link may stop working after a while, and anyone who has it can listen without signing in, so share it with care.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| call_id | The call's ID, from Find CallRail Calls | str | Yes |
| include_transcript | Also get what was said. Needs CallRail's Premium Conversation Intelligence plan | bool | No |
| include_recording | Also get a link to the recording. Anyone with the link can listen, without signing in | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| call | The call. Its summary and sentiment need Premium Conversation Intelligence | CallRailCallDetails |
| transcript | When asked for: what was said, or empty if the call has no transcript or the plan doesn't share it | str |
| recording_url | When asked for: an MP3 link, or empty if the call was not recorded. Save the file if you need it later: the link can stop working, for healthcare accounts within a day | str |

### Possible use case
<!-- MANUAL: use_case -->
**Call Notes**: Summarize a call's transcript and save it as a note on the call.

**Quality Check**: Read how an enquiry was handled.
<!-- END MANUAL -->

---
