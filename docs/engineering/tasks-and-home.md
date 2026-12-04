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

## Otto's email

`NotificationType.TASK_UPDATE` (templates `task_update.*`, product stream) is
one email from Otto when tasks need the person or have a result, never for
progress. It follows the Alerts switch and the unsubscribe link, as the Alert
does, and it shares the daily limit on product email with its siblings: an
email the limit drops is not sent later, and its tasks stay on Home.

- **When.** The scheduler job `send_due_task_updates` runs every
  `TASK_EMAIL_CHECK_INTERVAL_SECS` (5 minutes). While neither `expert-tasks`
  nor `expert-tasks-test` may exist in PostHog (with no PostHog key, as on a
  self-hosted or local stack, neither can) and `FORCE_FLAG_EXPERT_TASKS` is
  not set, it returns without a query. Otherwise it hands each due account
  to the notification work queue (`PassWorkKind.TASK_UPDATE`).
- **Which tasks.** A candidate is `NEEDS_YOU`, or `DONE` with a result not
  seen on Home since it came, in a chat that is not archived, not skipped on
  Home since it entered its state, entered within `TASK_EMAIL_LOOKBACK_HOURS`
  (48). A state is entered at the task's latest `status_changed` or
  `needs_you` event, or its creation. Level 1 logs `needs_you` when a task
  starts needing the person and again each time it is asked something new:
  an approval parked this run (also one parked in the turn that answered
  another, though the count is the same; the event saves the cards' review
  ids), a question or a credential request asked in a run the person wrote
  in (also right after they answered the last one; a question card answer
  counts), a question an approval hid until now, or a sign-in, a pause or a
  result it cannot confirm in words that differ from the ask before. So a
  new ask has its own quiet period and lookback, and a skip on Home covers
  only the ask it saw. Fewer approvals left to answer asks nothing new and
  logs nothing; nor does a seen mark or any other write. Nor does a question
  asked again in a turn the person did not start (a schedule, a subtask's
  follow-up, a message another session sent with `message_session`): the
  open question is cleared on any user-role turn, so only a message the
  person wrote shows that they answered it.
- **Per account.** An account is due once its newest candidate entered its
  state `TASK_EMAIL_QUIET_SECS` (10 minutes) ago, or its oldest one has waited
  `TASK_EMAIL_MAX_WAIT_SECS` (30 minutes) past that; every candidate of the
  account then goes in one email. Nothing is sent while tasks are off for the
  account, or while the person wrote in one of their chats within
  `TASK_EMAIL_ACTIVE_SECS` (10 minutes).
- **Once per state.** A task is told about once each time it enters a state
  (a new status, or a new ask as above): an `email_sent` event after that
  entry means it was told. So a new ask is told even in the same words, and
  an ask that only shrinks is not told again. Nor is an ask that holds
  nothing the task's latest email did not tell, however it grew and shrank
  since: no card an ask since that email was opened for still waits, and
  either the latest ask was opened for approval cards (so every card left
  was waiting when that email went) or the task waits on the very question
  that email told, back after an approval hid it. A question is known by
  when it was asked: asking it again, or anew, gives it a new time. The
  state is the status plus what the task waits on and when its open
  question was asked, or plus the result's summary, fingerprinted in the
  query (`backend/data/expert_task_emails.py`). Before the email is queued the
  tasks are locked and read again, and an `email_sent` event is written only
  for a state that is still the task's current one and still due; the email
  is built from what that read returns. A failed publish loses that email
  rather than risk a second one.
- **What it says.** Tasks that need the person first, then results, oldest
  first within each; at most `TASK_EMAIL_MAX_TASKS` (5) are listed and the rest
  counted. With one task the button opens its chat at its card; with several,
  each task links to its card and the button opens Home.
- **The link.** `/copilot?sessionId=<chat>#task-<task id>`
  (`backend/copilot/tasks/card_link.py`). The chat's task card uses
  `task-<task id>` as its element id.
- **Chat approvals.** With tasks on, the chat's awaiting-review alert leaves
  out approvals an open task holds (`find_task_by_link`). The keeper links an
  approval after the alert was raised, so the alert engine and the Briefing
  re-derive each chat alert among their conditions first
  (`review_alerts.sync_chat_review_alert`, which resolves the alert or
  refreshes its count and never raises it anew). While one of a chat's
  approvals is a card parked within `KEEPER_LINK_HOLD` (an hour) that no task
  has yet, its alert is held back, neither told nor resolved, because the
  keeper gives the card to a task when the turn that parked it ends; a card no
  task takes within the hour is told by the alert. No hold where the keeper
  gives the card to no task: in an archived chat, in a thread that works for
  another chat and has no task of its own (the chat that asked keeps the
  task), or in a row the keeper has already read past
  (`chat_task_watermark`). Those cards are told after the usual debounce, as
  with tasks off. A held alert keeps the account due on every pass of the
  alert engine, so the rest of the account's conditions go out only once one
  of them has sat out the debounce itself, and still go out together. The
  keeper should call the
  same function, through the DatabaseManager (`sync_chat_review_alert`), at
  the end of `keeper._keep` once a turn's approvals are linked. With tasks off
  the alert is as it was.
- **Previews.** `task-update-needs-you`, `task-update-ready-with-file` and
  `task-update-three-at-once` in `backend/notifications/design_system_fixtures.py`.
- **Analytics.** `task_update_runner.on_task_email_sent` runs in the consumer
  once a task email has really been sent, with the ids of every task it told
  about (`TaskUpdateData.task_ids`): the place for `expert_task_email_sent`.
