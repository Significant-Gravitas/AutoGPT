---
description: Publish draft Deputy shifts and tell staff.
layout:
  description:
    visible: false
---

# Deputy Publish Shifts
<!-- MANUAL: file_description -->
Publish draft shifts in Deputy, which shows them to staff and notifies them.
<!-- END MANUAL -->

## Deputy Publish Shifts

### What it is
Publish draft shifts in Deputy, as they are there at that moment: staff can see them from then on, open ones can be claimed, and Deputy notifies people the way you choose. If Deputy finds a problem, nothing is published.

### How it works
<!-- MANUAL: how_it_works -->
Looks up the shifts first: if any can't be found, nothing is published, and those already published are left alone. It then asks Deputy to publish the rest and notify staff in the way chosen; text messages can cost the business extra. If Deputy finds a problem with the shifts, its reasons are in the error and nothing is published.

A shift is published as it is in Deputy at that moment, so a change made after someone approved the draft goes out too. Use the same Deputy connection that made the draft.

Deputy publishes in the background, so the block looks again up to four times, waiting a little longer before each look, for a minute at most. Shifts it saw published are in `published_ids`; the others are in `unconfirmed_ids`, to check in Deputy before trying again.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| shift_ids | The shifts to publish, up to 100 | List[int] | Yes |
| notify | How Deputy tells staff. Text messages can cost the business extra. none still makes the shifts visible | "email_and_push" \| "sms" \| "sms_email_and_push" \| "none" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| published_ids | Shifts this run published and staff can now see. Deputy does not say whether each notification arrived | List[int] |
| unconfirmed_ids | Shifts Deputy did not refuse but does not show as published yet. Check Deputy before publishing them again | List[int] |
| already_published_ids | Shifts left alone because staff could already see them, so nobody was notified again | List[int] |

### Possible use case
<!-- MANUAL: use_case -->
**Approve, Then Publish**: Draft the week, let a manager approve it, and publish on their yes.

**Last-Minute Cover**: Publish an open shift so that staff can claim it right away.

**Quiet Correction**: Publish a small fix to the schedule without notifying anyone.
<!-- END MANUAL -->

---
