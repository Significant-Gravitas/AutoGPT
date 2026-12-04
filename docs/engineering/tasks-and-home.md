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
