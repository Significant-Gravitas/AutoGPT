# Tasks and the new Home

Working notes for the tasks build. Everything here sits behind one feature
flag that is off by default; with it off the product is unchanged.

## What a task is

A chat is a conversation with an expert. A task is work the expert keeps doing
after its reply, that repeats, or that waits on the person. A chat becomes a
task only when one of these recorded things happens in it:

1. The expert writes a to-do list (`TodoWrite`).
2. The expert sets something to run later or to repeat.
3. The expert stops to wait for the person (an approval or a question).
4. The expert gives the work to another expert.
5. The person starts a starter task, or asks to track a chat.

Nothing else starts a task. No model judges whether a chat is a task.

## Pieces

- **The task record.** One small saved row per task, plus an append-only
  event log. Home, Otto and the expert read the record, never the chat.
- **The task keeper.** Runs once after every expert turn, outside the chat.
  It never blocks or fails a turn. Level 1 sets status from saved facts and
  must be right on its own. Level 2 (typed questions) and level 3 (a small
  model for wording) can each be switched off.
- **The expert's view.** The open task record is handed to the expert at the
  start of each turn, so it keeps its place across compaction and days.
- **Chat.** A task card in the chat of the expert doing the work. Later
  updates quote the message where the task started.
- **Home.** One card at a time under the message box, grouped approvals, a
  team row, one idea on a quiet day, finished work one click away.

The sections below are filled in as each part lands.

## The switch

Everything is behind one boolean flag, `expert-tasks` (`Flag.EXPERT_TASKS`,
served to the browser as `FrontendFlag.EXPERT_TASKS`). It is off by default,
and off leaves chat, Home, prompts and tools exactly as they are today.

- **The one backend check** is `tasks_enabled(user_id)` in
  `backend/copilot/tasks/gating.py`: the flag is on for the user, or their
  stored arm of the `expert-tasks-test` experiment is `on`. It never raises
  (any failure reads as off) and keeps each answer for a minute per user.
  The arm is read only while PostHog may define `expert-tasks-test`, so with
  no test group no query is spent, and deleting that flag ends the test
  group. An arm read that takes over 1.5 s reads as off and is not kept, so a
  slow database never holds a turn or a page load.
  Task hooks run through `run_task_hook(user_id, hook, default=...)`, which
  returns before the hook's first task query when tasks are off.
- **The browser** reads only `useGetFlag(Flag.EXPERT_TASKS)`.
  `GET /api/feature-flags` serves it as true for a user on the `on` arm, so
  the page never reads experiment arms.
- **Locally:** `FORCE_FLAG_EXPERT_TASKS=true` in `backend/.env` and
  `NEXT_PUBLIC_FORCE_FLAG_EXPERT_TASKS=true` in `frontend/.env`.
- **For one account on dev:** create the boolean flag `expert-tasks` in the
  Dev PostHog project, off for everyone, with one release condition on the
  person property `email` equal to that account's email (signed-in reads send
  `email`). The backend and the page follow within a few minutes.
- **As a test group later:** make `expert-tasks-test` a multivariate flag with
  arms `control` and `on`, and store each user's arm with
  `experiments.assign`. A stored `on` turns tasks on for that user like the
  flag does; `control` leaves them off.
- **The keeper's optional levels:** `CHAT_TASK_KEEPER_JEV_ENABLED=false` turns
  off the Jev checks and `CHAT_TASK_KEEPER_LLM_ENABLED=false` the small model,
  each on its own. The saved-facts level always runs while tasks are on.

## The record

Three tables, added by one additive migration
(`20261204120000_add_expert_tasks`); nothing on `User`, `ChatSession` or
`Expert` changes.

- **`ExpertTask`**: one row per task. It belongs to a user and lives in one
  chat; deleting either deletes the task. Its Expert is nullable (Otto), must
  be one the user hired (never another user's or a roster template), and
  deleting an Expert outright leaves the task with none. One task per
  `(chat, origin_ref)`, so a signal read twice starts one task. Every write is
  a compare-and-swap on `version`: a writer that read an older version changes
  nothing and is told so.
- **`ExpertTaskLink`**: what a task is tied to (an approval card, a routine, a
  follow-up schedule, a background or child chat) as soft references, one task
  per `(kind, ref_id, tool_call_id)`. Approvals are consumed and their review
  ids reused, so the call id tells two cards apart.
- **`ExpertTaskEvent`**: an append-only log of what happened and which keeper
  level decided it, written in the same transaction as the change. `seq`
  orders a task's events exactly; events of one write share a timestamp.

Code: `backend/data/expert_tasks.py` (tasks and events; it also serves the
link functions of `backend/data/expert_task_links.py`) and the records in
`backend/data/expert_task_models.py`. Every function is scoped by user id.
Processes without Prisma (the copilot executor) call them through
`db_accessors.expert_tasks_db()`, which uses the database manager without
retries. A chat without a task has no rows and the chat's own reads and writes
never touch these tables.

## What starts a task

`backend/copilot/tasks/signals.py` finds the signals in a chat's saved rows
after a turn (the SDK engine's `TodoWrite` never runs our tool, so the rows are
the one place every signal shows up). A signal is a tool call with a saved,
non-error answer: `TodoWrite`; `schedule_routine` switching a routine on or
`schedule_followup` creating a schedule; an approval card, an open question or
a sign-in the expert waits on; `handoff_to_expert` or `delegate_to_expert`.
`backend/copilot/tasks/start.py` acts on them:

- A chat with an open task ties the signal's link to that task; a new task
  starts only when none in the chat is open. "Done" never starts one.
- A task keeps the newest message the person typed at or before the signal,
  and its first title is the first to-do item, else that message, trimmed.
- A handoff starts the task in the child chat, keyed `handoff:<from chat>`, so
  whichever chat's keeper sees it first creates it and the other finds it. A
  delegation keeps the task in the asking chat, linked to the child chat; a
  delegated thread or subtask starts no task of its own.
- Starter tasks and "track this chat" are explicit calls in
  `backend/copilot/tasks/starter.py` (`start_starter_task`, `track_chat`).

With tasks on, the system prompt gains `TASK_NOTES` (both engines; off, the
prompt is unchanged) and a plain Otto chat may use `handoff_to_expert`, which
now has its own tool group (`handoff`). Otto's handoffs record
`handed_off_from_expert_id = "otto"`, so the receiving chat reads as handed
over: its questions reach Home and Otto cannot poll it.

## The keeper

`keep_tasks_after_turn(TurnEnd)` in `backend/copilot/tasks/keeper.py` is
registered in `processor._run_turn` right after the turn is marked done and
runs once the turn has left the executor. It reads at most 300 rows after the
chat's reading point (a chat with no task only lets this turn's rows start
one), acts on signals, then per open task runs level 1 (`level1.py`, from the
facts in `facts.py`) and writes once with the version check. A lost write is
read again once; a run that a newer one has read past gives up. Rows already
read never count twice, so a run that fires twice changes nothing the second
time. Levels 2 and 3 are seams in `keeper.py` that change nothing yet.

An expert reset cancels the open tasks of the chats it archives
(`reset._cancel_tasks`, best effort, tasks on only); the keeper also cancels a
task whose chat is archived.

## Approvals

Each approval card a turn parks is tied to the chat's open task by the keeper
after the turn (nothing changes on the turn's own path). The link records the
card's subject, its headline and the turn it was parked in, so Home can show
the approvals of one kind from one park as one card
(`tasks/approvals.py::approval_group_key`: same task, same subject, same park
turn). A card parked in a later turn never joins an older group.

- **What the answers came to.** An answered card's result row now says whether
  the approved call worked (`metadata.held_call.succeeded`), since a tool's
  error is still an approved run. Level 1 counts each answer: sent, not sent
  (declined), failed, or can't confirm (the result was lost). A card shows the
  counts as one line (`result_line`): "8 sent, 2 not sent", "9 sent, 1
  failed".
- **Statuses.** A declined action is never retried: its result row tells the
  expert so. A failed action makes the task Stuck, never Done. A lost result
  waits on the person: "Can't confirm 1. Please check." An approval that
  expired ran nothing; the task waits on the new card the expert proposes. An
  open question comes first: answered approvals wait behind it. An archived
  chat (an expert reset) cancels the task.
- **The wake line.** With tasks on, the row that wakes the expert after an
  answer names the task: `Answers came in for the task "<title>".` followed by
  the line it always had. With tasks off it is unchanged.
- **One request, many answers.** `POST /api/review/action` already answers
  many cards of one chat at once, each approved or declined, and wakes once.
  It now takes an optional `surface` (`home`, `chat` or `email`), for
  analytics only.
- **Two answers at once.** An answer is written only while its card still
  waits, so when the chat and Home answer the same card together exactly one
  lands. The same answer twice reads as one; a different one is refused, and
  the page that lost shows "Answered elsewhere". A request answering several
  cards lands whole or not at all: if another answer took one of its cards
  first, none of its answers land, its other cards still wait, and the page
  can send them again.

## What the expert sees

- **The task record, every turn.** `backend/copilot/tasks/context.py`
  builds an `<expert_task>` block from the chat's open tasks (newest first):
  title, status, a window of steps (the one in progress and the next few;
  finished ones are only counted), where it stands, what it waits on and what
  it came to so far. It is at most 2,000 characters. Both engines add it to
  the turn's `<budget_status>` prefix, so every turn gets it (a schedule, an
  approval's wake and "Keep going" included) and no saved row or transcript
  keeps a copy: a compaction cannot take the expert's place away. A chat with
  no open task, or tasks off, adds nothing and reads no task. The tag is
  server-injected only; a typed copy is stripped.
- **The task notes.** With tasks on, the system prompt gains `TASK_NOTES`: the
  word is "task"; write the plan as a to-do list, do the work, ask when
  blocked; the platform keeps the status; carry on with the open task when the
  person comes back; when a task finishes, call `offer_next_step` instead of
  ending the reply with an offer. Otto's chats also get: hand ongoing work to
  an expert with `handoff_to_expert`, and answer "what is the team doing" with
  `list_team_tasks`. An expert's `<standing_work>` block says the same: a
  finished task's repeat is offered with `offer_next_step` (its schedule in
  `cron`), never also set up with `schedule_routine`. With tasks off the
  prompt is unchanged.
- **Two tools, declared only while tasks are on.** `offer_next_step(ask,
  button, title, prompt, cron?)` stores the one next step on the chat's open
  task (or the one that finished within the last hour), version-checked, with a
  `next_step_offered` event; a step the person already answered is not
  replaced. `list_team_tasks()` lists every open task and those finished in
  the last week, with whose each is, from the task records only; it is Otto's,
  never an expert's. Both are in their own tool groups (`tasks`,
  `team_tasks`), stay out of the capability catalog, and are not offered to
  external MCP clients.

## Chat

Code: `copilot/components/ChatTasks/` wires the presentational cards in
`copilot/components/ExpertTaskCard/` into the transcript. With tasks off the
chat renders exactly as before and asks for no tasks; a shared, read-only
chat never shows tasks.

- **Where a card goes.** A task's card follows the reply to the message that
  started it (found by `start_sequence`, else by the saved row id), as the
  prototype shows it under the expert's reply. A task with no start message
  goes after the last row saved when it began. A start older than the loaded
  messages waits until they are paged in. A handed-out task's pointer card
  follows the reply whose `handoff_to_expert` or `delegate_to_expert` call
  opened the other chat.
- **Live while a turn runs.** The newest open task takes the latest turn's
  to-do list (read from the turn's whole reply, even when a follow-up split
  it on screen), ticks forward only, the rule the keeper applies after the
  turn. The ticks a turn ends with stay, through the next turn too (a
  queued follow-up starts it at once), until the record changes or 25
  seconds pass, so no step goes back while the keeper writes; a later list
  only moves them on. An open task
  shows Working while the chat runs, except one that waits for the person's
  OK: nothing goes on without it, so it stays their call. The chat reads its
  tasks again when a turn ends and every 2 seconds for 25 seconds after
  (there is no push from the keeper yet), and every 30 seconds while a
  handed-out task is open.
- **Approvals.** A task waiting on approvals shows them in its card: the
  ask in a line (the keeper's `waiting_on`, else the first card's
  headline), then the chat's own approval queue (same request, same answer
  path, with "always allow" and "let Otto judge"), named for the task, with
  its Expert asking and buttons that name the action ("Send it", "Don't
  send any"). The chat's queue below leaves out only the cards a shown task
  card asks for, waits for the task list before it shows any (also when
  the tasks flag answers after the cards have shown), and does not read a
  card that moved into a task card as answered. When the chat has
  gone on below an asking card, its end says so and offers "Go to the
  task".
- **A later update quotes the start.** The server does not mark an
  expert's update, so the chat tells it from the saved rows: an expert reply
  whose turn the person did not start by typing (the row before it is an
  answered approval's wake or result, it opens with a background result, or
  it follows another reply directly, as a scheduled turn does) quotes its
  task's start message when the person has written since the task started.
  The task is the one whose approval was answered, else the newest one
  started before the update and not finished before it. Picking the quote pages older messages in,
  scrolls to the start and marks it and the card for a moment, and moves
  focus to the card.
- **Moving a task.** A task given to someone else is cancelled and its new
  task begins the moment it closed, so the new owner's pointer takes the old
  card's place. A closed card reads the task's log to say why it closed
  (stopped, given to whom, or cancelled), so a card stale in another tab
  says what really happened. A task that repeats on a schedule is not
  offered to anyone else, as the server refuses that move. After any action
  every task list is read again (both chats' and Home's), and focus goes to
  the card that shows the outcome when the control that had it is gone.
- **Tracking.** A plain chat offers no way to track it, as in the
  prototype; a stopped card offers "Track this chat" again.
- **Links.** `/copilot?sessionId=<chat>#task-<id>` (Otto's email, Home)
  scrolls to that card once the chat's tasks are in and the chat has
  settled, showing the card's loading shape until then. A jump first lets
  go of the chat's hold on its end, so it is not pulled back down, and
  marks the card with an outline for a moment.

## The tasks API

`backend/api/features/tasks/`, mounted at `/api/tasks`. Every route answers
404 while tasks are off for the user, before any task is read, and reaches only
the user's own tasks and chats: another user's id reads as missing. Home's
existing `/api/home` dashboard is a separate route and is unchanged.

- **Reads.** `GET /chat/{session_id}` (the chat's tasks and the tasks it
  handed out, for the pointer card), `GET /{task_id}` (one task and its newest
  50 events), `GET /home` (the feed). A task's `live_status` shows WORKING
  while its chat runs a turn, and CANCELLED when its chat was archived.
- **The feed in a fixed number of reads.** Open tasks (at most 100), the 50
  newest finished, the week's finished count, the team, then in bulk: every
  task's links, every task's chat (status, archived, open question), the
  waiting approval cards that are linked, and the scheduler only when a task is
  scheduled. Ideas are read only when the feed has no card. A feed of 50 open
  tasks makes the same reads as one with a single task.
- **Cards.** One card per ask: grouped approvals (same task, same subject,
  same park turn; never across tasks), a question, a sign-in (`setup`), a
  stuck task, a new result. Order: what needs the person, the card holding up
  the most other waiting items first (approvals behind an open question in the
  same chat; the expert's other tasks waiting on a sign-in), then the oldest;
  then new results, newest first; skipped cards last, still shown and marked.
  A task whose chat runs a turn asks nothing.
- **Skip** marks the task and sends its card to the back until its chat's
  next turn; the task still waits and nothing else about it changes.
- **The team row** has Otto and each hired expert with one state (needs you,
  working, new result, scheduled with the next run, ready), counted from the
  same cards and tasks, so the row and the cards agree.
- **Quiet day.** With no card, the feed carries one idea (the first open
  suggested task, asked in the expert's voice) and up to three more behind
  "Another idea".
- **Acts.** `skip`, `seen`, `stop-tracking` (cancelled, reason "untracked"),
  `track` (a chat becomes a TRACKED task), `reassign` (a new chat for the
  other expert, handed over from the task's chat or from the chat that handed
  it out, so that chat's pointer follows the work; a message saying where the
  task stands is sent there as the person's; done steps carry over; the old
  task is cancelled with a `reassigned` event), `next-step`. Each is one
  version-checked write with its event.
- **The next step.** Yes with a cadence: a routine for the same expert,
  switched on and pinned to the chat, and a new SCHEDULED task linked to it.
  Yes without one: the step's prompt is sent to the same chat the way the chat
  API sends a message (same admission; a running turn takes it as the next
  message; at the running cap it waits in the turn queue) and a new STARTER
  task records it. The answer is claimed once on the task, so a double click
  starts one thing; when starting it fails the step is offered again.
- **Not yet.** `receipt` stays null until the trial receipt lands. Approval
  cards that belong to no task are not on the tasks feed.
