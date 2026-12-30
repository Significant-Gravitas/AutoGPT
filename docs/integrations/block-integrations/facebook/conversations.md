---
description: Read new Messenger conversations with your Facebook Page.
layout:
  description:
    visible: false
---

# Facebook Conversations
<!-- MANUAL: file_description -->
See who wrote to your Facebook Page on Messenger and whether anybody has answered.
<!-- END MANUAL -->

## Facebook Get New Conversations

### What it is
Get the Messenger conversations in which somebody wrote to your Facebook Page since the last check, with who they are, what was said and whether your Page has answered. Run it every few minutes to answer new messages quickly.

### How it works
<!-- MANUAL: how_it_works -->
Returns the conversations in which a person wrote since the last check, the longest waiting first. Each one has the last messages of both sides, with `is_new` on those that came since then.

`answered` is true when your Page wrote last, by hand or with an automatic answer. `reply_by` is when Facebook's 24-hour window closes.

Save `checkpoint` with Persist Information after the conversations are handled, in a step that runs after the answers, and give it to the next check. Until it is saved the same conversations come again, so a run that stops halfway loses none. Check `answered` before writing, so nobody gets two answers. The very first check has no checkpoint: it looks back `first_check_hours` from the moment it runs, so if that run stops, a message at the far end of that time can be missed by the next one. Set `first_check_hours` a little longer than you need.

Facebook shows apps only the newest 20 messages of a conversation. If more came at once, `older_messages_missing` says so. Photos and files are not included, but `has_attachment` says there was one.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| checkpoint | The `checkpoint` that the last check returned. Empty on the first one | str | No |
| limit | Most to return at once. The rest come with the next check | int | No |
| first_check_hours | How many hours back to look when there is no checkpoint | int | No |
| handled_ids | The `lead_id`, `comment_id` or `message_id` of each one that was handled already, to leave it out. For a run that stopped before it could save its checkpoint | List[str] | No |
| page | Name or ID of the Page to use. Only needed when your connection covers more than one | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| checkpoint | Where this check ended. Save it once everything it returned is handled, and give it to the next check. Until then the same ones come again | str |
| has_more | True when the limit left some out. Check again with the new checkpoint to get them | bool |
| conversations | Conversations with a new message, the longest waiting first | List[MessengerConversation] |
| conversation | Each conversation in turn | MessengerConversation |
| person_id | The person in each one in turn, for Send Messenger Message | str |
| message_id | The person's newest message in each one in turn | str |

### Possible use case
<!-- MANUAL: use_case -->
**Quick Answers**: Every few minutes, let Otto answer questions about hours, prices and delivery.

**Nobody Left Waiting**: Tell the owner about conversations that nobody has answered an hour before `reply_by`.

**Lead Capture**: Add people who ask for a quote to your CRM.
<!-- END MANUAL -->

---
