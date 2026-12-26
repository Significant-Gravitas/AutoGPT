# Multiplayer chats

Several people in one chat with Otto: Alice and Bob both send messages, both
read every reply, and each message runs as the person who sent it. This is
not the public share link (`/share`), which gives a read-only snapshot to
anyone with the URL.

This note is the plan and the record for the work on the orgs fork
(`personal/shared-chats` on `ntindle/autogpt`). It is cut into slices so the
team can take them one at a time; the table at the end says which are built.

## Decisions

Product calls, made 2026-12-03 after looking at how comparable tools behave
(Slack and Linear agents, Claude in Slack, Devin and Cursor in threads, and
ChatGPT's group chats, retired in July 2026 after about eight months):

1. **A chat with two or more people in it is organization content.** Admins can
   see that it exists and who is in it; retention and export apply. Its
   content stays visible only to the people in it.
2. **Each turn runs as whoever sent the message**: their access, their connected
   accounts, their spending. Nobody borrows anybody else's.
3. **Resources belong to a level: personal, chat or organization.** Using a
   personal one in a multiplayer chat needs its owner's approval once per chat
   (not per result). Organization-shared ones need nothing extra.
4. **Otto decides when to answer**, rather than only when @mentioned.
5. **The person asking approves their own spending and external sends.**
6. **Personal memory stays out.** Nobody's memory is read into a multiplayer
   chat or written from it; the chat gets its own memory later.
7. **Sharing a private chat makes a new chat.** The private one stays as it
   was, and the person sharing picks how much history goes along: all of it,
   from one of the messages on, or none.
8. **Bots.** In a Slack, Discord or Teams thread the people talking are the
   chat's people. Someone who hasn't linked their AutoGPT account gets a
   private "link your account" prompt and their message is held; if they
   link, it runs as them; if they don't, it is sent anyway under an identity
   they can claim by linking later. "Product experience first."

Engineering calls for the first version:

- Access is opt-in per call site (`participants=True`, `shared=True`), so
  everything that stays the creator's (rename, pin, archive, delete, the
  public share link, the chat's model connection and mode) is unchanged by
  default.
- The chat's running slot, stream and status stay its creator's, because every
  existing mechanism keys them to `ChatSession.userId`. The person is carried
  separately as the turn's sender (`CoPilotExecutionEntry.user_id`, the
  stream's `actor_user_id`). A missed call site therefore fails closed (a
  refused read or turn) rather than running as the wrong person.
- One turn at a time per chat. A message from someone else while Otto is
  answering is refused (409) for the client to send again once the reply
  ends; the sender's own follow-ups still join their running turn.
- Expert chats can't become multiplayer yet.
- Neither can a chat on someone's computer: it is for the person who started it.

## How it works

### Data

| What | Where |
| --- | --- |
| Who is in a chat | `ChatSessionParticipant` (`OWNER` / `MEMBER`, `leftAt`), unique per chat and person |
| Whether a chat is multiplayer | `ChatSession.isMultiplayer`, set when the first person is added, never cleared |
| Who wrote a message | `ChatMessage.authorUserId`, set on every new user message; `NULL` on older rows means the chat's creator |

Migration `20261203120000_chat_session_participants` is additive: existing chats
stay single-person and nothing is backfilled.

### Who can do what

| Action | Creator | Someone in the chat |
| --- | --- | --- |
| See it in their chat list | yes | yes (never pinned for them) |
| Read history, follow the live reply | yes | yes |
| Send a message (runs as the sender) | yes | yes |
| Send a message in a chat on the creator's computer | yes | no |
| Stop the running reply | yes | yes |
| Add people from the chat's organization (and team) | yes | yes |
| Take someone else out | yes | no |
| Leave | no (delete the chat instead) | yes |
| Rename, pin, archive, delete, public share link, model connection, mode | yes | no |

Everyone added needs execute access to the chat's organization (and team). The
person's own live access is checked on every request and every turn, so
leaving the organization ends their access even while their participant row
remains. A chat holds at most 20 people.

### Turns

- `POST /api/chat/sessions/{id}/stream` from someone in the chat admits the
  turn into the chat's slot (`slot_user_id` = creator) and dispatches it with
  `user_id` = sender. The executor loads the chat with `participants=True`
  and checks the sender's leases, so billing, rate limits, credentials,
  workspace files and approvals are all the sender's. That includes the rules
  an approval card sets ("allow in this chat") and the asking after a decline:
  each counts only for the person who gave it.
- At the start of each turn the executor reads `isMultiplayer` from the
  database (`refresh_multiplayer`), because a cached copy of the chat can
  predate people being added and the flag decides memory and the prompt.
- In a multiplayer chat, memory is off for the turn (both engines), the memory
  tools answer that memory is off, and chat-learning capture skips the turn.
- Otto's system prompt gets a closing "People in this chat" section listing
  who is in it and who sent the message being answered. Only multiplayer chats
  get it, so every other chat's prompt and prompt cache are unchanged.
- The sender's follow-ups queue onto their running turn as before; anyone
  else's message gets a 409 while that turn runs. If the creator is at their
  running-chat cap, a message from someone else is refused (429) rather than
  queued, because the queue promotes into its sender's own chats.

### Sharing a chat that already has messages

`POST /api/chat/sessions/{id}/participants` only works on a chat that is
already multiplayer or has no messages yet. For a private chat with history:

1. `GET .../shared-copies/preview?history=all|from_message|none&from_sequence=N`
   returns how many messages would go and which tools produced results in them,
   so the person sharing can see that, say, a Gmail tool ran in that stretch.
2. `POST .../shared-copies` creates a new multiplayer chat in the same
   organization and team, copies the chosen history (a start must be a user
   message, so no tool result is cut off from its call, and at most 1,000
   messages), strips the server-injected context from copied user messages (the
   creator's profile, memory, working directory), and adds the people.

Files referenced in the copied history stay in the original creator's
workspace; others in the chat can't open them yet (slice 4).

## API

| Method and path | Who | Does |
| --- | --- | --- |
| `GET /api/chat/sessions/{id}/participants` | anyone in it | who is in the chat |
| `POST /api/chat/sessions/{id}/participants` | anyone in it | add people (multiplayer or empty chats) |
| `DELETE /api/chat/sessions/{id}/participants/{user_id}` | creator; or yourself | take someone out, or leave |
| `GET /api/chat/sessions/{id}/shared-copies/preview` | anyone who can read it | what a copy would carry |
| `POST /api/chat/sessions/{id}/shared-copies` | anyone who can read it | start a multiplayer copy with these people |

`GET /api/chat/sessions` and `GET /api/chat/sessions/{id}` now return
`is_multiplayer`; each message carries `author_user_id`.

## Slices

| Slice | What | State | Done when |
| --- | --- | --- | --- |
| 0 | This document | written | the team agrees on the decisions and the order |
| 1 | People in a chat: participants, authors, list, read access, the participants API | built, tested | Bob, added to Alice's chat, sees it in his list and reads it live; Carol doesn't |
| 2 | Turns run as their sender: slot split, executor load, scope checks, 409 rule, memory off, people in the prompt | built, tested | Bob's message runs a turn as Bob in Alice's slot; Alice's message during it is refused |
| 3 | Share as a copy (history choice, preview) | built, tested | Alice shares a private chat with Bob from a message on, and her private context stays behind |
| 3b | Web: People dialog (list, add, leave, remove, share as a copy with a preview), author names on others' messages, "shared" icon in the sidebar, the 409 shown as a toast | built, tested | the flow above works from the chat header |
| 4 | Resource levels: per-chat approval to use a personal resource, provenance on results, files visible to everyone in the chat, chat memory | not built | Bob's turn asks Alice once before using her Gmail in this chat, and the result says so |
| 5 | Bots: sender-resolved identity in organization-bound servers, link prompt with a held message, claimable identity, membership and seat checks | not built | in a bound Discord server an unlinked person is prompted, and once linked their held message runs as them |
| 6 | Otto decides when to answer in a busy chat | not built | conversation between people doesn't trigger a reply unless it's for Otto |
| 7 | Live multiplayer: presence, visible queue instead of 409, named Stop, status (Working / Waiting on a person / Done) | not built | a second person's message waits in a visible queue and runs next |
| 8 | Governance: admin view of multiplayer chats and their people, removal on leaving the organization, per-chat spend cap | not built | an admin sees which chats exist and who is in them, not their content |

Slices 1 and 2 stand on their own and can merge first; 3 needs 1; 3b needs 1–3;
5 needs 2 and the organization binding for bots from the orgs work.

## Known gaps in what's built

- The chat's model connection (the platform, or a personal Codex subscription)
  and its mode stay the creator's settings. On a chat that runs on the
  creator's Codex subscription, someone else's turn fails: the subscription is
  looked up as the sender's and isn't found. Each person still picks the model
  for their own messages.
- How cloud computers work in a chat with several people is still to be decided.
  Today a turn only gets a computer made for its sender, and the chat remembers
  one. So when the sender changes, the earlier computer stays paused and the new
  one starts without its programs, screen and unsaved files. Deleting the chat
  ends only the computers made for the person who deletes it. Erasing the
  account the chat belongs to also ends the one the chat remembers, whoever it was
  made for, as it holds what was done in that chat.
- Background subtasks started by one person's turn aren't cancelled when someone
  else presses Stop.
- The "needs you" question Otto raises in someone else's turn doesn't reach
  their Home yet, and the chat title is generated only from the creator's turns.
- Files Otto creates in one person's turn live in that person's workspace, and
  the others can't open them (slice 4).
- Participant rows aren't removed when someone leaves the organization; their
  access ends anyway, because every request checks it (slice 8 cleans up).
- No end-to-end test runs a full turn with a model yet; the tests cover the
  scheduling boundary (sender, slot, stream, author) and the executor's checks
  separately.
- The web dialog lists the whole organization when adding people; in a team
  chat, someone outside the team is refused with a 422 (no "who can be added"
  endpoint yet). "From a message" offers only the messages loaded on the page.
- `POST /participants` answers 409 both for a full chat and for a private chat
  with messages, so the dialog can't switch to the copy flow on its own; it
  decides from the chat it has loaded instead.
- A message seen live has no author until the chat is read again, so its name
  appears on the next read.
- The copy preview names tools, not the account behind them (a connected
  account's tool shows by its tool name); provenance comes with slice 4.
- **The roster Otto was told.** It names the creator's experts anywhere in the
  organization while the chat is theirs alone, and stays in the first message. The
  tools ask each time (`copilot/expert_reach.py`), so others would see names and
  roles at most. A private chat with messages can't gain people today, only be
  shared as a copy, so check what a copy shows of it.

## Tests

- `backend/copilot/participants_db_test.py`: rows, reads, list visibility and
  pins, leaving and rejoining, the cap, authors, stale cached copies.
- `backend/api/features/chat/participants_test.py`: the participants and
  shared-copy routes, and a participant reading the chat.
- `backend/copilot/multiplayer_turns_test.py`: a participant's turn runs as
  them in the creator's slot; someone else's message is refused; the turn reads
  the multiplayer flag from the database.
- `backend/copilot/multiplayer_prompt_test.py`: the people section, memory off,
  the memory tools' refusal.

The database tests need a migrated database and Redis, like the other
organization isolation tests.
