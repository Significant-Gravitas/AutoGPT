---
description: Score, tag, note or mark CallRail calls as spam.
layout:
  description:
    visible: false
---

# CallRail Call Updates
<!-- MANUAL: file_description -->
Change what CallRail keeps about a call. The API key needs Allow Writes turned on.
<!-- END MANUAL -->

## Call Rail Mark Call As Spam

### What it is
Mark a CallRail call as spam. CallRail then challenges this caller on later calls, and takes a call from the current billing cycle off the call log, reports and bill. It can't be undone from here. The API key needs Allow Writes turned on.

### How it works
<!-- MANUAL: how_it_works -->
Marks one call as spam. CallRail then challenges that caller on later calls, and takes a call from the current billing cycle off the call log, reports and bill. It can't be undone from here, which is why it is a block of its own.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| call_id | The call's ID, from Find CallRail Calls | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| call_id | ID of the call marked as spam | str |

### Possible use case
<!-- MANUAL: use_case -->
**Robocalls**: Mark a call as spam after a person has confirmed it is one.
<!-- END MANUAL -->

---

## Call Rail Update Call

### What it is
Add a note or tags to a CallRail call, or set its lead status or value. Existing notes and tags are kept unless you choose to replace them. The API key needs Allow Writes turned on.

### How it works
<!-- MANUAL: how_it_works -->
Adds a note or tags to a call, or sets its lead status or value. What is already there is kept, unless you choose to replace it. A note already on the call isn't added again, so a repeated run is safe. CallRail keeps one note per call, so if someone else, or another run, changes it at the same moment, one of the changes can be lost. A tag name CallRail doesn't know becomes a new tag in that company.

The change is sent once: if CallRail's reply is lost, the error says to check the call before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| account | Name or ID of the CallRail account. Only needed when the API key reaches several; the ID saves a request on every run | str | No |
| call_id | The call's ID, from Find CallRail Calls | str | Yes |
| note | Added below the call's note, unless it is already in it | str | No |
| replace_note | Put the note in place of the one already there | bool | No |
| tags | Tags to add. A name CallRail doesn't know yet becomes a new tag in that company | List[str] | No |
| replace_tags | Put the tags in place of the ones already there | bool | No |
| lead_status | How to score the call; not_scored clears the score. A caller already marked as a good lead on another call shows previously_marked_good_lead on this one | "unchanged" \| "good_lead" \| "not_a_lead" \| "not_scored" | No |
| value | What the call is worth, e.g. 250. Empty leaves it unchanged | float | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| call_id | ID of the call | str |
| updated | What was set: note, tags, lead_status or value. Empty when the note was already there and nothing else was given | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**Score Leads**: Mark a call as a good lead when its transcript mentions a booking.

**Close the Loop**: Put the job's value on the call that brought it in.
<!-- END MANUAL -->

---
