---
description: Get new leads from your Facebook lead ads.
layout:
  description:
    visible: false
---

# Facebook Leads
<!-- MANUAL: file_description -->
Get the people who filled in a form on your Facebook lead ads, so a workflow can contact them within minutes.
<!-- END MANUAL -->

## Facebook Get New Leads

### What it is
Get the people who filled in a form on your Facebook lead ads since the last check: name, phone, email, every answer, and which form and ad they came from. Run it every few minutes to call, text or email new leads quickly. Only contact them about what they asked for.

### How it works
<!-- MANUAL: how_it_works -->
Reads the Page's lead forms, or the one you name, and returns the leads that came in since the last check, oldest first. `name`, `email` and `phone` come from Facebook's own questions; `answers` holds every answer by the name of its question, and `consents` the optional checkboxes.

**Keeping your place.** Facebook has no "unread" list, so the block returns a `checkpoint`. Save it with Persist Information and give it to the next run:

- Save it in a step that runs after the ones that contact the leads, not straight from this block. A run that stops before that gets the same leads again next time, so none is lost.
- A run that stops after contacting somebody, but before saving, contacts them again. Set `limit` to 1 and run the workflow often to keep that to one lead at most: each run then handles one and saves its place. With a higher limit, keep a list of the `lead_id`s that were handled and pass it as `handled_ids` after a run that stopped halfway.
- Several leads in the same second, or one that Facebook shows a few minutes late, are still returned once each.
- When `has_more` is true, the limit left some out. The next check returns them.

The first check, without a checkpoint, looks back `first_check_hours` from the moment it runs. If that run stops before it saves one, a lead at the far end of that time can be missed by the next check, so set it a little longer than you need. If there are more leads than one check can read, it fails and returns nothing rather than leave some out.

One check reads up to 100 forms. A Page with more has its archived ones left out first; to read one of those, name it in `form`. With more than 100 forms in use, the block fails until you name one.

`ad_id` is empty for leads that didn't come from an ad, and when the connection can't see the ad account. If a business limits who may see its leads, it has to allow this app in Meta Business settings, under Leads access. If you host AutoGPT yourself, Meta gives your app an empty list of leads, without an error, until it has approved the app's `leads_retrieval` permission. Facebook allows using a lead only to answer what the person asked for.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| checkpoint | The `checkpoint` that the last check returned. Empty on the first one | str | No |
| limit | Most to return at once. The rest come with the next check | int | No |
| first_check_hours | How many hours back to look when there is no checkpoint | int | No |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |
| form | Name or ID of one lead form. Empty covers all of the Page's | str | No |
| handled_ids | The `lead_id` of each one that was handled already, to leave it out. For a run that stopped before it could save its checkpoint | List[str] | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| checkpoint | Where this check ended. Save it once everything it returned is handled, and give it to the next check. Until then the same ones come again | str |
| has_more | True when the limit left some out. Check again with the new checkpoint to get them | bool |
| leads | New leads, oldest first | List[FacebookLead] |
| lead | Each new lead in turn | FacebookLead |
| lead_id | The ID of each one in turn | str |

### Possible use case
<!-- MANUAL: use_case -->
**Speed to Lead**: Every five minutes, text each new lead and call them if they don't answer.

**CRM Entry**: Add each lead to your CRM with the form and ad it came from.

**Owner Alert**: Message the owner when a lead asks for a job above a certain size.
<!-- END MANUAL -->

---
