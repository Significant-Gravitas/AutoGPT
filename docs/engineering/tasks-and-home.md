# Tasks and the new Home

Working notes for the tasks build. Everything here sits behind one feature
flag that is off by default; with it off the product is unchanged.

## What a task is

A chat is a conversation with an expert. A task is work the expert keeps doing
after its reply, that repeats, or that waits on the person. A chat becomes a
task only when one of these recorded things happens in it:

1. The expert writes a to-do list (`TodoWrite`).
2. The expert sets something to run later or to repeat.
3. The expert stops to wait for the person (an approval, a question, or a
   new hire's opening question card).
4. The expert gives the work to another expert.
5. The person starts a starter task, or asks to track a chat.
6. A reply the person asked for ends with a saved file in a chat with no
   task: it is a finished task with that file.

Nothing else starts a task. No model judges whether a chat is a task.

## Pieces

- **The task record.** One small saved row per task, plus an append-only
  event log. Home, Otto and the expert read the record, never the chat.
- **The start during the reply.** Watches the turn's stream and creates the
  task the moment a signal shows, off the turn's path, so Home shows the
  work from the first reply on. It creates, and ticks steps as each to-do
  list streams so Home's count follows the chat card's; everything else is
  the keeper's.
- **The task keeper.** Runs once after every expert turn, outside the chat.
  It never blocks or fails a turn. It starts a task the reply did not, ties
  links, ticks steps the reply did not and sets status. Level 1 sets status from saved facts
  and must be right on its own. Level 2 (typed questions) and level 3 (a
  small model for wording) can each be switched off.
- **The expert's view.** The open task record is handed to the expert at the
  start of each turn, so it keeps its place across compaction and days.
- **Chat.** A task card in the chat of the expert doing the work. Later
  updates quote the message where the task started.
- **Home.** Under the message box, a heading that sums up the page, then
  four sections in a fixed order (Needs you, Ready for you, In motion, Every
  week), the team row, one idea on a quiet day, finished work one click away.

The sections below are filled in as each part lands. How the build was
compared with the prototype, every difference found and what was done about
each, is in the [design pass record](tasks-and-home-design-pass.md).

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
  the page never reads experiment arms. It asks for the arm only when the
  flag said no, and that ask enrols the account, so a signed-in account's
  first page load is where most accounts join the test group.
- **Locally:** `FORCE_FLAG_EXPERT_TASKS=true` in `backend/.env` and
  `NEXT_PUBLIC_FORCE_FLAG_EXPERT_TASKS=true` in `frontend/.env`.
- **For one account on the journeys stack:** its fake PostHog
  (`scripted_model/scripted_model/fake_posthog.py`) serves the flags a
  journey sets for its own account through
  `PUT /__posthog__/flags?distinct_id=<user id>`, so `expert-tasks: true`
  turns tasks on for that account through the flag (tasks group `flag`);
  see the journeys README's "Tasks" section.
- **For one account on dev:** create the boolean flag `expert-tasks` in the
  Dev PostHog project, off for everyone, with one release condition on the
  person property `email` equal to that account's email (signed-in reads send
  `email`). The backend and the page follow within a few minutes.
- **As a test group:** make `expert-tasks-test` a multivariate flag with
  arms `control` and `on`; its release conditions say who may be in it. The
  first time anything asks whether tasks are on for an account the flag
  leaves off, the switch stores the account's arm (`experiments.assign`,
  within the same 1.5 s limit), so accounts join the test where they would
  first see tasks. A stored `on` turns tasks on for that user like the flag
  does; `control` leaves them off. An account the `expert-tasks` flag already
  turns on is never put in the test. `tasks_group(user_id)` says which way
  tasks are on for an account (`on`, `flag`, or none), for the task events.
- **The keeper's optional levels:** `CHAT_TASK_KEEPER_JEV_ENABLED=false` turns
  off the Jev checks and `CHAT_TASK_KEEPER_LLM_ENABLED=false` the small model,
  each on its own. The saved-facts level always runs while tasks are on.

## The record

Three tables, added by one additive migration
(`20261205120000_add_expert_tasks`); nothing on `User`, `ChatSession` or
`Expert` changes. A second additive migration
(`20261208120000_add_task_origin_file`) adds the origin `FILE` to
`ExpertTaskOrigin`; nothing writes it with tasks off.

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

`backend/copilot/tasks/signals.py` says what starts a task (`signal_of`). A
signal is a tool call with a non-error answer: `TodoWrite`; `schedule_routine`
switching a routine on or `schedule_followup` creating a schedule; an approval
card, an open question or a sign-in the expert waits on; a new hire's opening
question card (`expert_onboarding`, "Which outcome should I start with?");
`handoff_to_expert` or `delegate_to_expert`. The SDK engine's `TodoWrite` never runs our tool, so
signals are read where both engines show every call: the turn's stream while
it runs, and the chat's saved rows after it.

**During the reply** (`backend/copilot/tasks/early.py`). The keeper reads
saved rows, and the SDK engine saves rows only every 10 messages or 30
seconds, so a task it starts would show only once the first reply ends. The
processor builds an `EarlyTaskStart` for each turn right before the engine
starts (none for a turn with no user, in an archived chat, in the onboarding
interview, or while `tasks_may_be_on()` is false, so nothing runs for a stack
where tasks cannot be on), and hands it every chunk beside
`turn.observe(chunk)`:

- At build it starts the flag read in the background and keeps what the chat
  held: the highest saved sequence (the turn's own rows come after it) and
  the newest row the person typed, which is the start. When the loaded chat
  does not end on the turn's own message (a stale cache; the engine adds it),
  that message is the start.
- `observe` never parses and never raises. It keeps the input of the signal
  tools (`TodoWrite`, `handoff_to_expert`, `delegate_to_expert`,
  `ask_question`, `schedule_routine`, `schedule_followup`,
  `expert_onboarding`; at most 32). An
  answer is a candidate only when it went through from a signal tool, or it
  waits on the person: a dict whose type is `approval_required`,
  `agent_builder_clarification_needed`, `need_login` or
  `setup_requirements`, or text that holds one of those words (a plain
  substring check). A wait counts even when the call reads as failed, as an
  outside tool's held call and a sign-in do. Anything else is dropped at
  once, so a large page or file read costs one substring check. Once the
  flag read has answered no, `observe` returns at once.
- A candidate is handed to a background task (`spawn_background_task`) with
  its own limit (`CHAT_TASK_EARLY_START_TIMEOUT_S`, 5 seconds). It waits for
  the flag, parses the answer, reads it as the keeper reads a saved pair
  (`rows.answered_call`, `signal_of` with the question open) and calls
  `start.start_for_signal`. Only the turn's first signal starts a task in the
  chat; each handoff and delegation is passed on. Once the first has gone
  through, `observe` drops every later answer at once but a handoff's, a
  delegation's, a to-do list's or a sign-in's (the same substring check for
  `need_login` and `setup_requirements`). Errors and the limit are
  logged and swallowed: the keeper starts the task after the turn as before.
- It creates the task (title, steps, start message, Expert,
  `lastSequence` at the turn's start, so the keeper counts every row of the
  turn). Links and status stay with the keeper, so an approval's link keeps
  the turn and place it was parked at.
- **Ticks during the reply.** Home reads the task's saved steps, so each
  to-do list the turn streams ticks the task the turn works on: the one its
  first signal started, else the chat's newest open task (the one the
  keeper ties the turn to, read once with the first signal). A tick is the
  keeper's own merge (`signals.merge_steps`: the list's names in its order,
  a step only moving forward, so only what the Expert marked done counts),
  with the plain standing line that goes with it, in one version-checked
  write with a `step_changed` event; a lost write is read again and tried
  once more. A list that streamed no input, a task already closed, or one
  whose `lastSequence` is past the turn's start (the keeper has kept the
  turn) is left as it is, and so is any task while its keeper has not yet
  read the rows saved before the turn (the last turn's keeper still running, as when
  a queued message or an answered card starts the turn at once), so that
  keeper never judges its turn against this turn's ticks. The task is read
  again once per tick while that keeper is behind, so ticks go on as soon as
  it writes; until then Home shows the last saved steps, for that turn only.
  The turn's own trailing user rows (its message, answered approvals, Home's
  answers) are not waited on. A row saved between turns, outside any turn
  (a background follow-up's notice, a refused or cancelled queued message,
  an engine-switch failure marker), counts as one the keeper has not read,
  so that rare turn's ticks wait for the keeper after it. The keeper after
  the turn then finds the steps already ticked and writes no second `step_changed`. With tasks off nothing
  is read or written.
- **A sign-in during the reply.** The moment an answer asks the person to
  sign in or connect an account ("Connect your apps"), first signal or not,
  the task the turn works on gets the sign-in's words
  (`early_writes.sign_in_write`): "You to connect GitHub", naming the app
  as the chat's "Connect your apps" card names it (`sign_ins.app_named`:
  GitHub, OpenAI, X, the frontend's own spellings, else the name the answer
  gives; one app or two; never an MCP server, a web request or a name a card
  may not show), else "You to connect an account". The reply often goes on
  (the Expert tries another way), so the keeper would read it only once the
  turn ends. The status is Working in the record; the views read such a task
  as needing the person at once (see the tasks API). A task stored Working
  takes the words alone and nothing is logged. A task the keeper stored as
  needing the person, or stuck, before a turn the person opened (it read no
  row of the turn, and for a question the person typed the turn's message:
  they answered, approved or connected) goes back to Working with the words
  and its step as its standing line, as Home already read it while the chat
  ran. That write logs `status_changed` (reason `sign_in_asked`) and, for a
  question, the person's `answered` entry, which the keeper after the turn
  no longer sees as waited on. The keeper reads those two entries of the
  turn instead (`sign_ins.reopened_from_question`), so the answer still
  settles a task with no steps (rule 7c) and is not logged twice. A
  question a turn the person did not open (a background job's result) is
  left waiting. Only a task with a step still open is written, under the
  same keeper rules as a tick; the keeper decides the sign-in after the
  turn as for any other.

**After the turn**, the keeper reads the signals from the rows past the
chat's reading point (`detect_signals`). Both paths act through
`backend/copilot/tasks/start.py`:

- A chat with an open task ties the signal's link to that task; a new task
  starts only when none in the chat is open. "Done" never starts one.
- A task is the chat's Expert's, except one a routine starts: that is the
  Expert's whose routine it is, as the routine's answer names it
  (`schedule_routine`'s `expert_id`), so a weekly summary Otto sets up for a
  teammate shows that teammate on Home's Every week and on the chat's card,
  never Otto. The call's own arguments are never read for it.
- A task keeps the newest message the person typed at or before the signal,
  and its first title is what they asked there, else the first to-do item,
  trimmed to 60 characters and without a closing full stop
  (`words.fallback_title`).
- **A short title from the start** (`backend/copilot/tasks/titles.py`). That
  plain title is the ask cut off, so every create (`titles.create_titled`,
  from `start._create_task` and `given.py`, during the reply and after the
  turn alike) gives the task a short one right away:
  - A chat's first task takes the chat's own title, the one the sidebar
    shows, only when it starts at the chat's first typed message, the one
    that title is made from (`plain_titles.starts_at_opening`): at creation
    when the chat has one, else the moment it lands.
    `service._update_title_async` saves the chat's title and then, only
    where tasks may be on (`tasks_may_be_on`), calls
    `titles.chat_title_landed`, which asks the account's switch, and gives
    the chat's first task that title while the task is open, starts at
    that message and its title is still the plain one. A create that read
    no chat title reads again right after it, so a title that lands
    between the two still reaches the task. A first task that starts at a
    later message (the chat began with a plain question) gets a short title
    of its own, as below, and a chat title that lands late leaves it.
  - The first work another chat gave this one (Otto's delegation or
    handoff) is created before the thread it runs in has a title, so it
    never waits for one. It makes its own short title from the work, in
    the background, and names the thread with it while the thread has no
    title (`update_session_title(only_if_empty=True)`, written once). When
    the thread's own title came first, the task takes that one instead,
    from the landing or from its own call. Either way the task and the
    sidebar end on the same words. A thread title no card may show (too
    long, or off the copy rules) leaves the task its own short title.
  - Any other task (a later one in a chat, a file reply in a chat that had
    a task) gets a short title from the same cheap call the chat's title
    makes (`titles.short_title`: `_generate_session_title`, its cost
    recorded as that call's is, the answer cleaned with the `card_line`
    rules and refused past 8 words). It runs in the background with its own
    limit (`CHAT_TASK_TITLE_TIMEOUT_S`, 8 seconds), apart from the
    creation's own 5, so a create never waits on it; a call that fails or
    runs out leaves the plain title. A chat with no title takes the task's
    (`update_session_title(only_if_empty=True)`).
  - Every write is version checked and made only while the title is still
    the plain one ("New task", or the ask that started the task cut to a
    title, `plain_titles.plain_title`), so it never replaces a title written
    since. A starter task keeps the title the person picked, and "Getting
    started" stays until the first to-do item replaces it: both are created
    with their own title, never the chat's or a short one
    (`plain_titles.may_be_plain`), as a kickoff chat's title is the hidden
    kickoff's, not anything the person asked. A task that got
    neither title is named by level 3 on its first keeping (see Level 3).
    The chat's title generator itself is unchanged, and with tasks off
    nothing here runs: a task is created only with tasks on, and
    `chat_title_landed` returns before any task read.
  - The sidebar shows the title during the reply too. Its list is read
    every 10 seconds and again when a turn ends, so a chat whose first task
    the card already showed by its title stayed "Untitled chat" until then.
    The chat's title is saved before its task takes it. So while a reply
    runs, once the chat's task read shows a task and the sidebar still
    holds no title for the chat, the chat reads the sidebar's list again
    (`ChatTasks/useSidebarTitle`). It does so once per chat and task title,
    never on a loop, and not after the turn, when the sidebar's own read
    after a turn covers it. A task created before the chat's title lands
    shows its plain title first; that read then comes too early, and the
    sidebar names the chat at its own next read. With tasks off the task
    list is never read, so the sidebar reads its chats as before.
- **An Expert's opening question.** A new hire's kickoff turn opens the
  onboarding card (`copilot/expert_kickoff.py`), which sets no open question
  on the chat but waits on the person all the same, so it starts a WAITING
  task. Nobody asked anything yet (the kickoff row is hidden), so the task is
  titled "Getting started" (`words.GETTING_STARTED`), and the first item of
  its first to-do list renames it while it still has that title and no start
  message. Skipped ("Skip questions"), or answered by a reply that starts
  nothing, it closes quietly (rule 7c under "The keeper"). The account's
  onboarding screens are unchanged.
- `start_for_signal` creates: the task of work given to another Expert in
  the chat it was given to; in this chat a task only when none is open and
  the chat is not a subtask thread. The keeper then ties the run's signals
  to the open task, or to the one it started.
- A task a turn starts is keyed `turn:<turn id>` (`signals.turn_ref`), by the
  start during the reply and by the keeper alike. Creates are unique per
  `(chat, key)` (`create_expert_task` returns the existing row), so the
  second writer finds the first's task, even when the stream gave the calls
  in another order than the rows hold them.
- Starter tasks and "track this chat" are explicit calls in
  `backend/copilot/tasks/starter.py` (`start_starter_task`, `track_chat`).
- **A reply that saved a file.** After a turn that completed, in a chat with
  no open task, no signal and no work another chat sent, a
  `write_workspace_file` call that went through starts a task (origin
  `FILE`, keyed by the turn) when the newest user row before it is one the
  person typed in the chat: a schedule's turn, a subtask's follow-up, an
  answered card's wake and work another chat sent are not replies to them.
  Its title is what they asked; level 1 finishes it in the same run with
  the file (rule 7e), so Home shows the result like any other. A subtask
  thread starts none, a failed or stopped turn none, and a chat with an
  open task puts the file on that task's result as before. Only after the
  turn: the start during the reply makes no file task.

**Work given to another Expert** (`backend/copilot/tasks/given.py`). A
handoff (`handoff_to_expert`) hands work over for good; a delegation
(`delegate_to_expert`, and a new hire's first task, which runs as one) gives
it to the teammate's thread, which reports in its final message. Either way
the work is the receiving Expert's task, in the chat it was given to, with
`from_session_id` naming the chat that gave it: that chat shows a pointer to
it and has no task of its own for it, and Home shows the Expert working. A
delegation counts whatever the teammate got to (running, queued, unconfirmed,
or already answered within the wait); one that errored or was cancelled
starts nothing. `delegation.py` tells the threads apart: a teammate's thread
(`is_teammate_thread`) has another Expert than the chat that opened it; a
subtask thread (`run_sub_session`, `works_for_another_chat`) keeps its
caller's Expert, and the chat that started it keeps the task, so it starts
none.

Three writers start the same task, and the key makes them find each other:

- The first work a chat gives a thread is keyed `handoff:<from chat>`,
  which the giving side knows before the thread has a row. The delegation
  tool starts it as it sends the work to a thread it opened
  (`run_delegated_turn`, through `early.start_given_work_soon`: spawned
  before the dispatch and never awaited, only while `tasks_may_be_on()`,
  with the flag read first, its own limit, `CHAT_TASK_EARLY_START_TIMEOUT_S`,
  and errors logged and swallowed). The giving chat's start during the
  reply and its keeper start or find it from the tool's answer
  (`given.start_given_work`). Its start message is the thread's first typed
  row, filled in by the thread's keeper once saved (`start.with_start_message`).
- Later work sent to a thread opened before (`delegated_session_id`) is
  keyed by the row that brought it, `handoff:<from chat>:<sequence>`, which
  only the thread knows, so the giving side starts nothing for it and a
  refused send leaves no task behind. The thread starts it from a signal
  whose start row is that work (`given.given_draft`), or after its turn
  with no signal at all.
- A handed-over chat, or a teammate's thread, with no task open and a fresh
  row the delegating chat sent (a user row whose metadata has
  `from_session_id`) starts that work's task, keyed the same way, even with
  no signal (`given.start_sent_work`). A task of that work that has closed
  (stopped, say) is never started again. During the reply, work whose row
  is not saved yet starts nothing: the keeper keys it after the turn.

The title is the work as sent, without the bracketed notes the platform puts
in front of it ("[Delegated task from Otto, ...]", "[Context: ...]"). A note
runs to the bracket that closes it, so Otto's background may hold blank lines
and brackets of its own (`opening.work_text`); a row the person typed in
a teammate's thread themselves starts a task of its own, with no pointer.
Nothing wakes the chat that delegated when the work lands after its turn
(see Not yet under Otto's email).

With tasks on, the system prompt gains `TASK_NOTES` (both engines; off, the
prompt is unchanged). For work with more than one step it asks for the to-do
list first, before any other tool, so the task starts as the reply does. A
plain Otto chat may use `handoff_to_expert`, which now has its own tool group
(`handoff`). Otto's handoffs record
`handed_off_from_expert_id = "otto"`, so the receiving chat reads as handed
over: its questions reach Home and Otto cannot poll it. In Otto's own chats
the notes add (`OTTO_TASK_NOTES`): "When a teammate's work comes back in
time, give its result in your reply; when it does not, say who has it."

## Starter tasks

Onboarding knows tasks through one call, `start_starter_task` in
`backend/copilot/tasks/starter.py`, which `update_suggested_tasks` makes
(through `onboarding_dump/starter_tasks.py`) when a suggested task newly
becomes sent with a chat, often before the chat's first message is saved, in
which case the keeper's first run fills in the task's start message. It needs
the user, that chat, the task's title and prompt, the Expert the chat is with
(None for Otto) and where it was started, and it answers the chat's one
starter task, the same task on every call. Tasks must be on for the user: with
tasks off it reads and writes nothing and answers None, so onboarding stays
exactly as it was.

Each idea Home offers asks with a finished sentence ("Want a churn and
trial-to-paid digest every Monday, in Slack?") and, for the first visit's
card, says what the customer will get. Both are stored on the suggested task
(`SuggestedPrompt.ask`, and `gets`, up to four `IdeaGet` lines of a label and
a detail) by `onboarding_dump/idea_asks.py`. Once the plan job's
`replace_plan` lands, `write_soon` starts one background call that the plan
and the onboarding screens never wait on, and only with tasks on for the user
(`run_task_hook`; the switch's first read enrols an account the flag leaves
off, as at any other decision point). The greeting cannot write them: its
instructions come from Langfuse in production. The call is a structured one
on the cheap aux tier (`copilot/inference`, kind `idea_asks`), 20 seconds for
the call and 30 for the whole write; it comes before any plan, so the platform
pays for it as for the greeting (its cost row is on the platform cost log and
charges the person nothing). An ask is kept only when it is one card line
(`words.card_line`: no links, no markup, never "agent", "job", "subtask" or
"sandbox"), one
sentence ending in "?", at most 120 characters; a line on what they get only
with a label of at most 30 characters and a detail of at most 60, and no
digit, amount or share in either, since nothing is known yet that a number
could come from. What fails is dropped. The write is conditional on the row's
`updatedAt` and merges into the rows by id and title, re-reading on a lost
write, so a dismiss or a send made since stays, and a new take gets none of
the old take's words. A failure is logged and swallowed. Rows stored before,
written another way (the plan step settling on a plan, a reader storing the
role set) or for an account with tasks off carry neither: such a row is
stored and served exactly as before (`SuggestedPrompt` leaves both keys out
when empty), and Home words it from the title (`card_copy.idea_ask`): "Want
me to ..." before a known verb (the usual ones, and the first word of every
role set's and generic starter's title), else the title quoted ("Want me to
start “every Monday, a digest”?").

## The keeper

`keep_tasks_after_turn(TurnEnd)` in `backend/copilot/tasks/keeper.py` is
registered in `processor._run_turn` right after the turn is marked done and
runs once the turn has left the executor. It reads at most 300 rows after the
chat's reading point (a chat with no task only lets this turn's rows start
one), acts on signals (a task the reply already started is open by then, so
the keeper ties the turn's signals to it; a start still in flight and the
keeper find each other's task by the turn's key), then per open task runs
level 1 (`level1.py`, from the facts in `facts.py`) and writes once with the
version check. A lost write is
read again once; a run that a newer one has read past gives up. Rows already
read never count twice, so a run that fires twice changes nothing the second
time. In a chat with more than one open task, a run reads from the lowest
point any open task has read to (`lastSequence`), so a task whose keeping
failed in one run, while another task's write went through, reads those rows
again on the next run; each task counts only the rows past its own point, and
signals come only from rows past the chat's reading point
(`chat_task_watermark`, the highest point any task has read to), so nothing
is started or tied twice. Levels 2 and 3 run between level 1 and the write
(`levels.py`); with both off, or unavailable, the keeper is level 1 alone.

The onboarding interview is never a task. It is an ordinary chat whose
Otto asks with `ask_question`, which is a signal, so both writers stop for a
chat whose `metadata.kind` is `onboarding_interview`
(`onboarding_interview.is_onboarding_interview`): `EarlyTaskStart.for_turn`
builds no watch and the keeper returns right after it reads the chat. The
chat's frontend reads no tasks there either: `ChatMessagesContainer` turns
tasks off inside `InterviewSurfaceContext`, so the interview polls no task
list and draws no task card, chip, pointer or note (policy E: onboarding
does not change). Otherwise a closed interview task would count as finished
this week and hide the first visit's starter card on Home.

In a chat with more than one open task, each counts only what is its own
(`facts.gather_facts`). A task counts the answers to the cards linked to it,
and a card waits for it only while the link waits and the card was parked for
the link's own call (`expert_task_cards.waits_on_card`, the rule Home and the
email read too; review ids repeat, so an answered link never counts a new
card under the same id). What no link ties to a task belongs to the task the
run's signals tie to, the chat's newest open task (`start.signal_task`): the
open question, a sign-in, a pause, the latest to-do list, files written, and
an answer no task's card holds. A failed turn still makes every open task in
the chat Stuck.

Level 1's reads are bounded too. Whether a linked follow-up is still set to
run is asked of the scheduler for at most a second (`facts.SCHEDULE_READ_S`;
the scheduler leaves reads unanswered while it restarts on each deploy), and
no answer reads as unsure. A task whose facts take longer than half
`CHAT_TASK_KEEPER_LEVEL1_RESERVE_S` gets no write this run, and the next task
is kept as if it had failed.

Levels 2 and 3 never cost level 1's write:

- They share the run's time, not level 1's. They stop
  `CHAT_TASK_KEEPER_LEVEL1_RESERVE_S` (5 seconds) before the run's limit
  (`CHAT_TASK_KEEPER_TIMEOUT_S`, 20 seconds), start no call whose wait no
  longer fits, and a level still running then is cut off. Every open task
  still gets its level 1 write in the time kept. The chat config refuses
  call timeouts that would not let one task's slowest levels (two Jev calls
  and one small-model call, each with its margin) fit before the reserve.
- A write that fails with the levels' part (a word the database refuses, say)
  is made again with level 1's part alone, and a task whose keeping fails
  never skips the next task.
- The second try after a lost write asks no level again: it keeps the first
  answer when the other writer changed nothing the levels read (marking the
  task seen, say), else writes level 1 alone. A tick during the reply that
  lands first moved only the steps and their standing line; when level 1
  decides the same on the task read again, the first answer is kept too, so
  a late tick never costs the turn what levels 2 and 3 added.

Level 1 treats an Expert's opening question card as an open question (rule
2): while the card went through and the person has not written since
(`RowFacts.card_open`, read from the turn's rows like a sign-in), the task
needs the person and waits on "Your answer"; their answer is logged like a
question's (`level1_answers.question_answered`). Otto's email does not tell
it: the item of a question is the chat's open question, which the card
never opens.

A sign-in names its app (`RowFacts.sign_in_app`, from the newest sign-in
the person has not written back to), so the task waits on "You to connect
GitHub"; one that names no app waits on "You to connect an account". A
sign-in the work finished without is closed (rule 2): every step ticked, or,
for a task with no steps, a file saved after it in a completed turn
(`RowFacts.filed_after_sign_in`). The rules after it then decide as usual,
so a task never waits on a sign-in beside a full set of ticked steps. A task
with no steps that finished without saving a file still waits on it: nothing
on the record says the work finished.

Level 1 closes a task as Done when every step is done and nothing is open or
scheduled (rule 7). Two more rules close a task on its answers
(`level1._answers_settle`). They come after the schedule checks, so a waiting
approval, an open question, a sign-in, a result to check, a failure, a pause
or a schedule still wins:

- **Declined parts (rule 7b, reason `declined_parts_closed`).** The turn
  completed after taking at least one answer the person gave on the task's own
  cards, no step failed, and the open steps (to do or in progress) are at
  least one and no more than the declined answers the task has counted
  (`result.not_sent`, so declines from an earlier round count too). The open
  steps are kept as to do, never in progress, so no Done card shows a step in
  progress, and the result line says what was not done ("3 created, 2 not
  created"). A to-do list has no "not done" state and nothing ties a card to a step, so an Expert
  leaves a declined item open, often renamed ("Create folder Test 2 (you
  declined, not created)"); the count of declines is the saved fact that
  holds. The task notes (`prompting.TASK_NOTES`, tasks on only) tell the
  Expert to take a declined item off its list, so rule 7 usually closes the
  task and 7b is the safety net. The rule counts and never matches names: a
  task whose open steps happen to be no more than its declines closes even
  when one of them is other work. A later turn that took no answer never
  closes open steps.
- **No to-do list (rule 7c, reason `answers_settled`).** A task with no steps
  whose completed turn took at least one of its own answers is Done. An
  approvals-only task otherwise never finished. The person's reply to the
  question the task waited on (the chat's, or the opening question card's)
  is one of its answers, so a question whose answer's reply starts nothing
  (no to-do list, card, schedule or open question) closes too. So does one
  whose reply asked for a sign-in, which took the task back to Working
  during the reply, and then finished without it (a file saved after the
  ask).
- **The opening question closed quietly (rule 7c, reason `setup_closed`).**
  An Expert's opening question that rule 7c would close while it still has
  the placeholder title, no start message and nothing to show (see below)
  closes as Cancelled, not Done. "Skip questions" sends a plain message, so
  a skip closes this way, as does an answer whose reply starts nothing. It
  was never work: nothing counts or lists it as finished (the week's count,
  the finished list, Otto's email and the trial receipt read Done only),
  the chat's task list leaves it out (`views.closed_quietly`, by the reason
  of its newest `status_changed` event), so the chat shows no card for it,
  and the receipt does not count it as a task had
  (`expert_task_reads.has_tasks`, `count_tasks_started`). An opening
  question the person stopped tracking or gave to someone else keeps its
  card ("Track this chat", or where it went); the receipt leaves those out
  too, as no work was done. A file, a count, a step done or a next step
  still closes it Done. A question asked in the chat still closes Done.
An answer to a card in these rules is one the person gave, approved or
declined; a card that expired or closed ran nothing and decided nothing, so
it settles no task.

A task that closes as Done with nothing to show (no file, no count of what
its answered actions did, no step done and no next step offered) is marked
seen in the write that closes it, with `seenAt` equal to its `finishedAt`.
Home shows no result card for it and Otto's email tells no finish
(`expert_task_email_sql`: a result seen at its finish is no item, which
holds although the database stamps the entry into DONE a moment after the
keeper reads its clock). A next step the levels add in that write (the
reply's repeat, or level 3's one-time step) is something to show, so that
close is not marked seen; a repeat Otto's reply offers later for a task
that closed seen clears its `seenAt`, and the result shows as new. An
opening question with nothing to show is not Done at all (`setup_closed`
above), so it never reads "I finished “Getting started”.".

A task a reply that saved a file started (origin `FILE`) is Done once its
turn completes with no step open (rule 7e, reason `file_saved`), with the
file as its result ("Finished: report.md"); anything that waits on the
person, a schedule or a failure still wins.

One more rule closes delegated work (rule 7d, reason `delegation_answered`):
work another chat delegated to a teammate's thread (a task with
`from_session_id` in a thread `is_teammate_thread` names) is Done once a turn
there completes with no step open, since the thread reports in its final
message. A list all done is rule 7; a step left open, a stopped or failed
turn, a schedule, or anything that waits on the person keeps it open. The
files the teammate saved are the result's files, so the pointer's record in
the chat that delegated it and Home's result card show them.

Level 1 keeps an open task's standing line equal to the plain line for the
task as decided (`words.fallback_standing`: the step in progress, or what
the task waits on as one sentence: "Waiting on your answer", "Waiting on you
to connect GitHub", "Waiting on your OK on 2 actions", and any other
words after "Waiting on you:"), from its first turn on, whatever the other
levels do: it writes the line whenever the stored one differs, so a new task has
one after its first turn and no line from before a change outlives it. A
closed task keeps none. No other level writes a standing line.

An expert reset cancels the open tasks of the chats it archives
(`tasks/reset_hook.cancel_reset_tasks`, called from
`experts/reset.reset_expert`; best effort, tasks on only); the keeper also
cancels a task whose chat is archived.

A turn the allowance refuses before it runs ends on the pause marker, and the
processor tells the keeper it paused, so its task asks the person (rule 5)
rather than reading as working.

A schedule's run that completed is logged as delivered
(`tasks/delivered.log_delivered`, after the run's own keeping): one
`delivered` event, with the turn's id, on the task tied to the routine or
follow-up that fired it (its `routine` link by the run's routine id, else its
`followup` link by the schedule id), while that task is SCHEDULED. The
processor names the routine and the schedule on the `TurnEnd` only for a run
its owner set up (`ScheduledTurnOrigin.purpose` "followup"); a turn put off
to a budget reset (a resume or a send) is the chat's own. The task is found
by its link, not by the chat the run lands in: a routine lands in its own
thread by default (THREAD), or in a fresh chat each time (FRESH), and only a
PINNED one, as a next step's repeat is, lands in the task's chat. A failed or
stopped run logs nothing, and so does one that left the task waiting on the
person (an approval it parked in the task's chat): it has not delivered yet.
A run kept twice logs once (its event is looked for among the task's newest
20). The write bumps the task's version and nothing else. Home's Every week
counts weeks in a row from these events alone (see "The tasks API").

### The packet

Levels 2 and 3 read one packet per task (`backend/copilot/tasks/packet.py`,
with its parts and caps in `packet_fit.py`). It is built from the rows the
keeper already read, never from another read of the chat, and it looks at
no more than the newest 300 of them. It has three parts:

1. The record: title, status, the standing line written last turn, what it
   waits on, and a window of steps: the one in progress and the next few.
   Finished steps collapse to a count ("12 of 30 done").
2. The latest messages: the last few the customer or the expert wrote, each
   trimmed, plus the customer's last ask when it is not one of them.
3. This turn's actions, one short line each: the tool called and what came
   back ("called send_email -> ok", "the customer declined send_email").

Each part has a share of one byte cap. Over its share a part drops what is
oldest or furthest away first, then shortens what is left; the newest
message and the step in progress are shortened but never dropped, so a
3-step task and a 300-step task give packets of the same size. A customer's
message trimmed from the latest is kept, shortened, as their last ask. Open
steps before the one in progress are counted apart ("2 earlier steps not
done"), never as steps after it. Tool arguments and outputs, file contents
and code blocks never go in, nor do control characters or halves of a
broken character pair; every text goes through `packet_text.clean_text`.
Invisible marks (a zero-width space, a soft hyphen, a joiner) and marks
drawn on a digit are read past by every test below, so they hide nothing,
and kept in the text sent, so an emoji, a keycap or a word that needs a
joiner goes in as written. A line shaped like a secret is replaced by
`[withheld]`, and a message holding a private key, or a secret split across
its lines, is withheld whole. Ordinary text comes first: a list, a note, a
to-do item, a tracking number, a link or prose that names a password or a
key without giving one goes in as written, even where that lets a rarer
way of writing a secret through (see the known gaps below). The filter is
extra protection: the classifier service (Jev) already reads similar text
elsewhere in the product without one, and the shapes it misses are listed
under the known gaps below.

The test (`secret_shape.py`) starts from the Sentry scrubber's: known key
prefixes, a value given for a secret's name in any common phrasing ("PIN
number: 1234", "CVV is: 123", "PIN-1234", "the password for the wifi is
...", "the PIN for my card is 1234"), a short code given for a PIN, a
card's security code or a one-time, sign-in or door code, and any long run
of letters and digits. Only a password may be a plain word: ":" or "="
gives any value for it, and "is" one that says no state of it ("the
password is incorrect", "is already set" go in). For a key, a token, a
credential, a PIN, a card's code or "pass" alone, only a value with a
digit, a symbol or a capital inside counts, so "API key - rotate it
monthly", "the credential is invalid", "the output pin is already defined"
and "boarding pass" go in. "basic" or "bearer" before a plain word is
prose, and a run of letters and digits counts only when a long piece of
it, between underscores or a link's slashes, holds both, so file names and
links go in. A code whose name names other numbers too (an OTP, an auth,
door or access code) is four to eight digits that are no year right after
its name ("OTP 2026 rollout plan" goes in), and a bulleted line is a value
only after a line that ends giving one ("Password:").

A payment card number is replaced by `[withheld]` where it stands and the
rest of the message goes in (`card_number.py`). A card number is one
unbroken run of 13 to 19 digits, or groups in a layout card brands print
(4-4-4-4, 4-4-4-4-3, 4-6-5, 4-6-4 and the like) split all the way through
by one kind of separator, of a length its network issues (Visa 13, 16 or
19 digits, Diners 14, Amex 15, the rest 16 to 19), that passes the Luhn
check. A card's own layouts (one run, groups split by spaces on one line,
or by a dash, dot or underscore with no space) are withheld anywhere.
Groups split the way a list is written (one per line, by a tab, a comma, a
semicolon, a slash, a colon, a pipe, a plus sign, a bullet or a mark with
a space after it) count only beside a word for a card ("card", "Visa",
"CVV"). A run of groups is tested whole, never in part, so a run of five
or more groups of four (a tracking number, a row of codes or phone
numbers) is no card, and a number of another size beside a card ("Card
1", a security code after it) is not part of it. A number after its label
(order, tracking, invoice, ticket, booking, reference, ID, IMEI, ISBN,
ICCID), after "+" or a country code, after a slash, after an IBAN's head,
touching a letter, or joined by a dot to another number (a decimal) is
never one.

The known cost, ordinary text still withheld: four 4-digit numbers in a
row split by spaces or a dash, or an unlabelled number of 16 to 19 digits,
when its digits read as a card (about one in twenty-five; two 8-digit
phone numbers on one line split only by spaces are one such row); a list
split as above with a word for a card near it, when it reads as one; a
long hexadecimal hash (a commit's, a page ID) in any text, which reads as
a key; and any word after "Password:" or "password =".

Known gaps, secret shapes that go in unchanged:

- A card number split the way a list is written (one group per line, by
  tabs, commas, semicolons, slashes, colons, pipes, plus signs, bullets or
  marks with spaces) with no word for a card within 60 characters before
  it or 30 after. Split by line breaks or tabs, it goes out with its groups
  joined by single spaces, since the packet joins lines.
- A card number right after a four-digit number (five groups of four in a
  row), after a label that names another kind of number, after "+" or a
  country code, after a slash, touching a letter, or as the part after a
  dot of a decimal number.
- A number whose length its network does not issue (a 16-digit number
  with Amex's first digits, a 14-digit one outside Diners' ranges, a
  13-digit one that is not a Visa), whether or not a card was meant.
- A plain word given for a key, a token, a credential, a PIN or a card's
  code; a password given with "is" when the word reads as a state, an
  adverb or a participle (it ends in "ed", "ly" or "ing", or is a word such
  as "already" or "temporary"); a value right after "pass" or "pass
  number", or a plain word after "pass:".
- A credential sent after "Basic" or "Bearer" that is one plain word of
  letters in one case, up to 15 letters.
- A key with slashes inside a link, or in lower case, whose pieces between
  slashes are all under 16 characters or hold no digit.
- A PIN or a code named with a filler other than "number", "code", "no."
  or "#" (such as "num" or "nr"), or given after an unusual mark (such as
  "~"); a lowercase "pin code" or "pin number" with five or more digits,
  which reads as a postal code; an OTP, auth, door or access code that is
  a year-like number right after its name, or a number on the next line.
Task titles sent to Jev's which-task question are cleaned the same way.

Its settings, all in the chat config: `CHAT_TASK_KEEPER_PACKET_MAX_BYTES`
(default 12,000 bytes, at most 24,000), `CHAT_TASK_KEEPER_STEP_WINDOW` (6
steps after the one in progress, at most 8), `CHAT_TASK_KEEPER_MESSAGE_COUNT`
(4), `CHAT_TASK_KEEPER_MESSAGE_MAX_CHARS` (600, at most 4,000) and
`CHAT_TASK_KEEPER_ACTION_MAX_CHARS` (160, at most 1,000). Jev's request
encodes the packet twice, so quotes and backslashes can cost it four bytes
each: level 2 halves a packet whose request would be cut, up to three
times, and skips Jev when none fits.

### Level 2: Jev checks each turn

`backend/copilot/tasks/level2.py` asks Jev typed questions about one task in
one call, on its packet: what the turn did to the task (`started`,
`advanced`, `finished` or `none`), and for each step in the window whether it
is `done`, `not_done` or `cannot_tell`. With more than one open task in a
chat, a first call on the titles alone asks which task the turn was about;
only that task is checked, and "none" or an unsure pick checks none. The
pick is logged on each open task's write as a `keeper_decision` (`this`,
`another` or `none`, with its probability).

Only an answer at or above the floor counts, read from the probability of the
chosen answer (not Jev's overall confidence). Unsure, a timeout, an error, no
`TYPESAFE_API_KEY` or the switch off change nothing: level 1's decision
stands. A sure "finished" closes a task only when level 1 has it working,
the turn completed, its schedule could be checked and no step failed; with
an approval waiting, a question open, a schedule set or unknown, or a
failure, it is refused and logged. It is refused
too while Jev is as sure a step in the window is not done. "Started" never
starts a task; it leaves a `hint` event. A step only moves forward, from to
do or in progress to done; a done step is never reopened and a failed one is
left to level 1. If those ticks leave every step done on a task that may
close, it is done, as level 1's rule 7 would have it, and level 3 is not
asked to settle it. Each answer, every step's included, is a
`keeper_decision` event at level 2 with its probability and whether it was
applied, and a status level 2 sets is credited to level 2 in the decision
summary.

Settings: `CHAT_TASK_KEEPER_JEV_ENABLED` (default on, and off without a
key), `CHAT_TASK_KEEPER_JEV_TIMEOUT_S` (2 seconds, plus half a second
outside), `CHAT_TASK_KEEPER_JEV_MIN_PROBABILITY` (0.6) and
`CHAT_TASK_KEEPER_JEV_MODEL` (unset uses the gate's pinned Jev version). The
keeper logs its settings once per process, at its first run with an open
task. The journeys stack turns this level off.

`keeper_transcripts.py` holds a fixed set of made-up chats with the answer
Jev should give for each; `level2_transcripts_test.py` replays them with Jev
stubbed, and the same set can be run against the real service by hand.

### Level 3: a small model writes the words

`backend/copilot/tasks/level3.py` makes at most one call per task per run,
only when words are needed: the result line of a task that level 1 or Jev
closed this run (and its one next step when it offered none, below); the title of a task on its first keeping whose title is
still the plain one it was created with (`titles.title_owed`: neither the
chat's title nor a short title reached it, none is being written in this
process, and it is not the chat's title; never a starter task's, whose title
the person picked); and, when Jev leaned "finished" without being sure,
whether the turn did finish it (yes, no or cannot tell). The title is asked
as a name for what the customer asked for, never how far the work got. A
run that needs none of these, such as any later run on a task that stays
open with Jev sure or not asked, makes no call. It reads the same
packet as level 2, through `copilot/inference` on the aux
tier (`InferenceKind` `task_keeper`), after the user's allowance is checked.
Its spend is billed as background work on the chat (weekly budget only).

An answer that came back too long, empty, on more than one line, marked up,
holding a web or mail address or a control character, or off the copy rules
is replaced by the fallback in `backend/copilot/tasks/words.py`. An address
is "www.", four numbers with dots between, or any dotted name whose last part
is letters, unless that part is a file name ending on `words.FILE_EXTENSIONS`
("plan.pdf" stays). None of those endings is a top-level domain, which a test
checks against the public suffix list, so "refunds.zip", "notes.md" and a
name written with full-width dots are refused. A host name may hold letters
of any script and combining marks, and a top-level domain may be one outside
ASCII, so a dot between a letter, digit, hyphen or mark and any top-level
domain in that list ("café.com", "refunds-desk.рф", "例え.jp") is an address
too. An ideographic full stop (`。`, `｡` or `︒`), which a browser reads as a
dot in an address, counts as one between two digits ("192。168。0。1"),
before a top-level domain alone ("refunds-desk。com", "refunds-desk。中国"),
and, after a host name whose last letter is not Chinese or Japanese, before a
top-level domain that words in another script follow straight away
("refunds-desk。comです", "café。com获取", "refunds-desk。中国で"), because
Japanese and Chinese put no space after an address in a sentence. Elsewhere,
as in Japanese or Chinese prose, it is an ordinary full stop, even between
ASCII letters ("資料はPDF。Excelは後で") or before a word that is a top-level
domain ("調べました。世界の動向"). The cost: prose whose words right after
`。` are exactly a top-level domain ("已经发送。中国，日本"), or that has a
top-level domain and then another script right after a Latin letter or a
number ("資料はPDF。Appで"), is refused and gets the plain line. A host name
written in Chinese or Japanese with words straight after its top-level
domain ("例え。jpで") is not caught. The title stays
as it was (the plain one: the customer's ask, else the first to-do item), and
the result line is
"Finished" with the names of the files the task saved. A model that cannot
be asked (switch off, no platform key, allowance spent, an error or a
timeout) changes nothing: level 1 writes that plain result line on every
finish that has none (`outcomes.finished_result`), so Otto's email tells a
finish whether or not the model wrote its line. With no platform key the
level is off and reads nothing, not even the allowance.

**A finished task leads with the Expert's conclusion.** Its `found`, the
sentence Home's result card and the chat's card lead with, comes from the
first of these that gives one: the Expert's own, with its next step
(`offer_next_step`); else level 3's, asked in the same call as the result
line for a task level 1 or Jev closed this run, from the end of the reply
that finished it (`<last_reply>`: the Expert's own words since the task was
last kept, the last 1,500 characters, made safe as the packet is), only for
the task this run's signals tie to, and kept only as
`conclusion.found_line` keeps it; else the sentence in that reply that
states the result (`conclusion.reply_conclusion`, no model, written by
level 1 in the closing write through `outcomes.finished_result`, so it also
fills a task Jev or level 3 closed and works with this level off); else
none, and the card leads with the result line or "I finished “…”." as
before. The reply's sentence is the newest of the best kind: a stated pick
("my pick", "my recommendation", "bottom line", "verdict" and the like) in
bold, then one not in bold, then a softer word for one ("I'd recommend",
"best fit", "go with" at its start and the like) in bold, then one not in
bold, then a whole bold sentence of four words or more. So "If Instagram
matters most, I'd recommend Later instead." after "My pick is Buffer."
never takes the pick's place. A sentence that weighs an alternative (it
opens on "If", "Unless", "When", "Should", "Otherwise", "Alternatively",
"Instead" or "Want", though not "When it comes to" or "Instead of") or
offers more work ("I can", "I could", "let me know", "tell me", "if you
want" and the like) is never taken, nor is "I'll go with", which plans
what comes next. Only the Expert's own text since the task was last kept
is read (never the
customer's, a tool's answer, an earlier turn or a quote), each reply's
whole lines within its first 20,000 characters, 60,000 in all, and no line
over 2,000 characters, heading, table row, code block, question or
sentence without a full stop; every pattern is linear in the line, so no
reply holds up the keeper. Only the task this run's signals tie to reads
the reply. Only that one
sentence is tried: when a card may not show it (a link, an id, a word a
card never shows, a tool the turn called), the card says "I finished
“…”.", never a weaker sentence that may name an older pick. The closing
write's level 1 `keeper_decision` event says who wrote the `found` it gives
(`"found": "model"` or `"reply"`; nothing when it keeps the Expert's), in
the database only. The result line's ask says to name no file, since the
card lists them and a line naming a `.md` file is refused as an address.

Nothing on a card rests on the Expert, or the model, saying it is done. The
words never set a status: a settled "finished" closes the task only when the
saved facts allow it, as Jev's does, and "finished" is only asked when Jev
was unsure. Besides that one title, no line the model writes reaches a task
that the saved facts (level 1) or Jev (level 2) did not close: no word list
can tell every rewording of "it is done" ("Following up after booking your
flights", "Booking confirmation number ABC123") from a plain name or a line
about the work in progress. So an open task keeps level 1's standing line,
worded from the record (the step in progress, or what it waits on), and a
task that only the model's own "finished" closed gets the plain result line.
The title is the one exception, and only on a task's first keeping when
nothing else named it: it is asked as a name for the ask, not a line about
the work, and a short title or the chat's own (which see only what the
customer wrote) comes first.
The steps on the record show what is done. With this level off nothing is
written beyond level 1 (its standing line, and the plain result line of a
finished task), and a card worded from the record alone uses the same
fallbacks (`fallback_standing`, `fallback_result`).

**Every finished task offers one next step.** The task notes ask the
Expert for it in the finishing reply, and in Otto's chat it goes on the task
Otto handed out (see "What the expert sees"). A repeat a reply offers as
text is a next step too (`reply_offer.py`, `reply_step.py`, no model): when
the reply's last sentence is a question that names a cadence ("Want your
expert to run this every Friday at 8:00?"), the keeper reads it into a cron
(no time is 9:00, "every week" is Monday unless it names days, "every
month" is day 1 unless it names one such as "the 15th", noon and midnight
as said, a part of the day sets am or pm, and 1 to 6 without either is the
afternoon). A cadence counts only where it says when, never before a noun
("every Monday meeting note", "what each month costs"), a possessive or
"last week", and "on Friday" is once. Anything else the question names
about when gives no row rather than a different one: a day name outside
the cadence, a second time, a time said for something else ("before your
10 am meeting"), an evening with no time, "every other week", so the
question and the button always agree. It stores the row a tool call would:
the server's button for the cron, the question when a card may show it
(else "Want this done every Friday at 8:00 AM?"), the task's own title (in
the person's words, so only its length is checked) and a prompt the server
writes, with a `next_step_offered` event
(`{"repeats": true, "by": "keeper", "from": "reply"}`). The task this run
closes with no step takes it when the reply is its own
(`TaskFacts.holds_chat_facts`; another task closing in the same turn does
not), read before level 3 so a level 3 that runs out of time or fails
keeps it, and level 3 is then asked for no step. A task still titled
"Getting started" or "New task" gets no row, since a routine by that name
says nothing of the work. In a
chat with no open task of its own (Otto's), it goes on the task
`offer_next_step` would pick, where it
fills a task with no step or replaces a one-time step the keeper wrote (the
teammate's keeper often runs first); a step a tool call wrote, a repeat, or
one the person answered stays. Only on a completed turn someone watched.
When a task that level 1 or Jev closed this run has none (`task.next_step` is empty when the keeper
reads it, after the turn), the same call also asks for one one-time step
(`level3_steps.py`): `next_ask` (the question), `next_button` (what a yes
does) and `next_title`; its prompt is the button's words, and it never has
a cron. It is stored as offered, with a `next_step_offered` event at level 3
(`{"repeats": false, "by": "keeper"}`), in the keeper's one version-checked
write. A yes only sends the button's words to the task's chat
(`api/features/tasks/next_step.py`), so a click sends exactly what the card
showed. Each line must pass `card_line` and the checks `offer_next_step`
makes (`offered_step.next_step_from`: the question under 15 words, and no
short form such as PM); a step whose words name a repeat ("every",
"weekly", "each morning", "schedule") is left out, since its yes cannot set
one up. A step left out is not asked for again in that run. None is asked on a turn nobody watched (a schedule or an
automation started it, as `offer_next_step` refuses one), for a task only
the model's own "finished" closed, or for a task that already has a step.
A step the Expert offers while the keeper writes wins: the keeper's write
loses its version check, and its second try writes level 1 alone
(`next_step` is one of the fields the levels read). With this level off,
unavailable or failing, no step is written, so a task can still finish
without one (a known gap).

Settings: `CHAT_TASK_KEEPER_LLM_ENABLED` (default on) and
`CHAT_TASK_KEEPER_LLM_TIMEOUT_S` (6 seconds, plus a second outside). The
model is the chat config's `title_model`. The journeys stack turns this
level off.

## Approvals

Each approval card a turn parks is tied to the chat's open task by the keeper
after the turn (nothing changes on the turn's own path). The link records the
card's subject, its headline and the turn it was parked in, so Home can show
the approvals of one kind from one park as one card
(`tasks/approvals.py::approval_group_key`: same task, same subject, same park
turn). A card parked in a later turn never joins an older group.

- **The words a card asks in.** Every held call is named from one table,
  `copilot/gate/headline.py::_ASK`, which the chat's card, its held row and
  rule chip, Home's approval cards, the old Home attention rows, the
  channels' cards and the review row all read. The rule: each ask names
  the outcome for the customer, with no tool words ("subtask", "block",
  "sandbox", "agent", "graph"); `gate/headline_test.py` fails any entry
  that uses one. Each entry has two phrasings: `alone`, when nothing names
  the call's object, and `named`, put before the object's name when an
  argument or a resolved id names it (the rest read the same both ways):

  | Tool | Alone | Before a name |
  | --- | --- | --- |
  | `bash_exec` | Run a command | |
  | `browser_act` | Use the open web page | |
  | `desktop_browser` | Use the browser on your computer | |
  | `run_capability` | Run a step (a block names itself: Run “Gmail Send”) | |
  | `message_session` | Send a message to another chat | Send a message to “Q3 planning” |
  | `run_sub_session` | Start a part of the task | Start “Find the right person at each studio” |
  | `delegate_to_expert` | Give a task to an Expert | Give a task to “Ada” |
  | `handoff_to_expert` | Hand this chat to an Expert | Hand this chat to “Ada” |
  | `install_expert_workflow`, `remove_expert_workflow` | Give an Expert a workflow, Take a workflow from an Expert | |
  | `grant_expert_credential`, `revoke_expert_credential` | Give an Expert an account, Take an account from an Expert | |
  | `confirm_expert_soul_update` | Confirm the Expert change | |
  | `create_folder`, `update_folder`, `move_folder`, `delete_folder` | Create a library folder, Update a library folder, Move a library folder, Delete a library folder | Create a library folder “Client notes” |
  | `move_agents_to_folder` | Move workflows into a library folder | |
  | `update_preset`, `delete_preset` | Update a preset, Delete a preset | |
  | `delete_skill`, `delete_workspace_file` | Delete a skill, Delete a file | |

  Every ask reads as a sentence with its article, as its neighbours do
  ("Delete a preset"), so Home asks "OK to delete a library folder?", never
  "OK to delete library folder?".

  Several held calls of one tool on one Home card ask together when the
  table has a group ask for that tool ("OK to run these 3 commands?",
  "OK to start these 3 parts of the task?"); it is looked up by the tool's
  name (`group_ask`), never by the ask's words. Without one they ask for
  the one thing they share, or the ask as it reads alone, counted ("OK to
  give a task to an Expert, all 3?"). These cards exist only while Auto
  mode is on, when `copilot-auto-mode` is served as `true` or `"enforce"`
  (its `"shadow"` variant holds no calls, so it shows none), so the words
  change for every such account, tasks on or off.
- **A part of the task's title.** `run_sub_session` takes a required
  `title` ("Up to 8 words, what this part does, written for the
  customer."), and its card is headed by it (`sub_work_title`): the title
  when it reads as a card line, cut to 8 words and 60 characters. A call
  can still come without one, since the SDK engine drops `required` from
  every tool's schema and the baseline engine does not check it; the tool
  ignores the title and runs the same. Then the card's name is made from
  the prompt: its first sentence that is not a persona ("You are a..."),
  without backticked code, `@@agptfile:` references, `block:` and `tool:`
  references, "via run_..." and UUIDs, and without the words that only led
  to them ("Use block:... to find" reads "Find"), at most 8 words. When
  nothing plain is left (a tool name, "block", "sandbox", markup or an
  address) the card asks "Start a part of the task". This fallback is the
  only place a prompt's words reach a card's headline. Home's grouped card
  shows each part as a row named by its title, so three parts no longer
  read "Start a subtask (1)", "(2)", "(3)".
- **What a card shows.** A card used to list every argument its call
  carried: "Waits up to 4 minutes 40 seconds", the raw prompt of a part of
  the task with its block ids, a folder's colour, a raw id. Now each gated
  tool has an allowlist beside its ask (`headline.py::CARD_SHOWS`): what
  leaves the platform or changes something the customer owns (a command, a
  message's text and channel, a workflow's inputs), the things it acts on,
  and its schedule. Never a model setting (`wait_for_result`, `timeout`,
  `background`, `dry_run`, `mode`, a colour or icon), an id, or
  instructions written for another model: the prompt and background of a
  part of the task, a delegation or a hand-over, a routine's prompt, a
  follow-up's message, or the message one chat sends another. A routine's
  card shows its title, its schedule and its Expert. The card stores which
  arguments it shows, in order (`shown`, built by `gate/card_fields.py`),
  and its `fields` label only those. An argument the headline already names
  is left out. An id shows only as the name it resolved to; an id that
  resolved to none, and any value that is only an id (a UUID, a run of six
  or more digits such as a numeric channel, a `block:` reference, a web
  page snapshot's element ref such as "@e14" that the browser tools act on),
  are left out, so a click's card reads "Action: click" and a target named
  in words ("Sign in") still shows (a known gap: `desktop_browser`'s card
  still lists its actions, refs and all, behind "View as JSON", since they
  carry the text it will type and a card always shows what a call sends;
  the fix is a worded summary of the actions), and a list counts the ids it could not name in its "+N more". A
  part of the task's `title` (when the headline had to cut it) and its
  `summary` show only when they hold no id, tool name, markup or address
  (`plain_words.plain_line`). A block's or a connected server's card keeps
  its own input, which is the customer's content (an email's body), and a
  tool with no allowlist (a held read's) keeps every argument; both store
  `shown` as null, as a row written before the allowlist reads. The
  frontend shows `shown` when it is present (`shownFieldKeys`, and the chain
  row's copy of the card), else every argument as before. The mobile app's
  approval tray reads the same payload and follows the same rules
  (`mobile-app/src/features/chat/components/ApprovalQueue/helpers.ts`,
  `fieldRows`): the `shown` arguments, an id only as its name, and a
  schedule only in words (a cron in the expert panel's words, "Every Monday
  at 8:00 AM", or "On a custom schedule").

  The stored `arguments` stay whole. A held call lost from Redis is rebuilt
  from them (`held._from_row`) and runs only if they hash back to the review
  id, so the card may hide an argument but never drop it
  (`held_db_test.py`, a card that shows part of a call still rebuilds all
  of it).
- **Schedules in words.** A `cron`, `crons` or `delay_seconds` argument is
  shown only in words, through its schema `format` (`cron`, `seconds`): the
  chat's card and Home through `ApprovalFields.formattedText` (the
  library's wording, "Every Monday at 08:00", and "2 hours"), the old Home
  attention preview and a linked channel's card through
  `gate/schedule_words.py` (the next step's wording, "Every Monday at 8:00
  AM"). A channel's card gains that one line ("Repeats every Monday at 8:00
  AM", "Runs in 2 hours") and lists no other argument, since an argument's
  text can carry markup or a mention the channel would act on. A schedule's
  reference fact reads "Runs every day at 7:00 AM", or "Runs on a schedule"
  for a cron these words cannot name. A schedule that cannot be worded is
  left off the card, never shown raw.
- **A part of the task's summary.** `run_sub_session` also takes an
  optional `summary` ("One or two plain sentences for the customer: what
  this part will do and what it works from; no ids, no tool names."). Like
  the title it never fails a call or a turn, and the tool ignores it. On
  Home a part is a row named by its title; a part with a summary opens to
  it, and a part without one is its title alone and does not open, as is
  any part with nothing more to show. The chat's card shows the summary as
  its one field ("What it does"). Both arguments are declared for every
  account; the tool schema budgets are measured with them.
- **The supervisor's reason, and how it is worded.** In Auto mode a call
  the mode leaves to the supervisor is judged by Jev first
  (`gate/jev.py`, the default `gate_first_stage` "jev"); on an ask, a small
  model writes the card's reason, and Jev's ask holds whatever it answers.
  Jev names the rubric question it rates likeliest, and that sets the
  card's doubt (`Judgement.doubt`, carried through the `Ruling` into
  `GateReviewPayload.doubt`): question 1, the call goes beyond what was
  asked, is a doubt about **scope**; questions 2 to 4 (it cannot be undone,
  it sends something out, or it does so another way) are a **risk**. The
  reason writer is told to word its line for the customer: for scope, one
  plain question in the Expert's voice about the extra work ("I found 12
  more studios that fit. Want me to include them?"); for a risk, one plain
  sentence naming what cannot be undone or what leaves the platform; never
  a tool name, an id or the word "call" (`jev.flag_line`). When it gives no
  usable line, the card says the plain sentence for the kind
  (`jev.unpinned_reason`): "This goes beyond what you asked. Want me to go
  ahead?", "This can't easily be undone, so I'm checking with you first.",
  "This sends something outside the platform, so I'm checking with you
  first." (for an outward call the judged tier lets run, "This may send
  something you would not want sent there, ..."). Every surface then words
  it the same way (`gate/supervisor_words.py::supervisor_line` for Home's
  attention rows and a linked channel's card, `supervisorLine` in the
  frontend for the chat's card and Home's approval cards, and in the mobile
  app for its approval tray): scope shows the
  question alone, with "Want me to go ahead?" added if the line is not a
  question; risk shows "Not sure this is safe." and the sentence. No doubt
  means the LLM decided alone (Jev off, timed out or failed, on the
  measured rubric, `action_rubric.txt`, which is untouched), the call was
  too long to judge, or the row was written before the doubt. When the LLM
  decided alone (`decided_by` "llm"), its reason is written for engineers
  and names no kind of doubt, so the card says "I want to check this with
  you before I go ahead." in its place and never "safe"; the reason stays
  in the stored payload for analysis. A card no model judged (too long)
  or written before shows "Not sure this is safe: {reason}" as before.
  `supervisor_words_test.py` writes its cases to the frontend's
  `supervisorLines.json`, which the frontend's test reads, so the two
  wordings cannot drift. When the check asks does not change: only the
  reason writer's words and the fallback sentences changed, and
  `jev_test.py` pins that the same Jev answers and model answers give the
  same verdict. These cards exist only with Auto mode, so the words change
  for every such account, tasks on or off.
- **The call a card names.** A card names its call by the model's own id for
  it, the id the chat saves the call and its result under, so the keeper,
  Home, the email and the chat's alert find it by the chat's call id. The
  baseline engine runs each call under that id; on the Claude Agent SDK
  engine the CLI names it in each MCP request's `_meta`
  (`claudecode/toolUseId`) and the copilot server's handler runs the tool
  under it (`sdk/model_call_id.py`). A card the gate parks for a tool
  registered straight onto the MCP server names no call, as below.
- **What the answers came to.** An answered card's result row now says whether
  the approved call worked (`metadata.held_call.succeeded`), since a tool's
  error is still an approved run. Level 1 counts each answer: done, declined,
  failed, or can't confirm (the result was lost). The result also keeps the
  past form of what the answered actions did (`verb`), from the words the
  card names the call with (`approvals.past_verb`: "created" for a library
  folder, "sent" for an email), or "done" when they did different things or
  name no action it knows; a result kept before the verb was recorded reads
  as "sent". A card shows the counts in that verb as one line
  (`approvals.result_line`, and `resultLine` on Home): "8 created, 2 not
  created", "9 sent, 1 failed", "9 sent, can't confirm 1".
- **Statuses.** A declined action is never retried: its result row tells the
  expert so. A declined part is closed: once the reply that took the answers
  ends with nothing waiting and no more open steps than declines, the task is
  Done and its result line counts what was not done ("3 created, 2 not
  created"; rule 7b under "The keeper"). A task with no to-do list is Done
  once the reply that took its answers ends with nothing open (rule 7c). A
  failed action makes the task Stuck, never Done. A lost result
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
  it came to so far. When a step still to do is named with a short form on
  the list (`short_forms.py`), it adds `Plain words: step 2 ("Draft the PM
  brief") uses PM.` and asks the expert to write it out on its next to-do
  update (up to three steps named); the stored name is not rewritten. A
  task listed and finished in one turn never gets that block, so the to-do
  tool's own answer carries the same note for every step on the list, in
  the same turn (`todo_note.py`: the baseline `TodoWrite`'s message, the
  SDK engine's PostToolUse context; tasks on only). It
  is at most 2,000 characters. Both engines add it to
  the turn's `<budget_status>` prefix, so every turn gets it (a schedule, an
  approval's wake and "Keep going" included) and no saved row or transcript
  keeps a copy: a compaction cannot take the expert's place away. A chat with
  no open task, or tasks off, adds nothing and reads no task. The tag is
  server-injected only; a typed copy is stripped.
- **The task notes.** With tasks on, the system prompt gains `TASK_NOTES`: the
  word is "task"; write the plan as a to-do list, do the work, ask when
  blocked; the platform keeps the status; take a part the person declined off
  the to-do list (never tick it or rename it to say so), do not retry it and
  finish the rest; carry on with the open task when the person comes back;
  in the reply that finishes a task, call `offer_next_step` once before the
  last words, with the conclusion in one sentence (`found`: the pick,
  recommendation or answer, as the reply states it), up to three findings
  that back it up (`points`, at most one caveat, last) and the one next
  step, its question plain and under 15 words; every finished task offers
  exactly one next step, and never a next step or a repeat in the reply's
  text. Step names are read by the customer (on
  the chat's card, on Home and in the email), so each names the step's
  outcome in plain, everyday words, written out in full (no short forms
  such as PM or QA), with no tool names, no states such as "(waiting
  on your approval)", no internal steps such as loading a procedure, and
  never the words subtask, block or sandbox; the platform shows when a step
  waits. The `found`, `points` and next step are written for the customer
  under the same three words. The server does not rewrite step names:
  steps merge by name between to-do lists, so a rewritten name would split
  one step in two. Otto's chats also get: hand ongoing work to
  an expert with `handoff_to_expert`, answer "what is the team doing" with
  `list_team_tasks`, carry a teammate's result that came back in time,
  never offer a next step or a repeat in text but call `offer_next_step`
  (when a teammate's work comes back, the step goes on their task and a
  repeat runs as theirs), and, asked to set up a teammate's repeat, pass
  their `expert_id` to `schedule_routine`. An expert's `<standing_work>` block says the same: a
  finished task's repeat is offered with `offer_next_step` (its schedule in
  `cron`), never also set up with `schedule_routine`. With tasks off the
  prompt is unchanged.
- **Two tools, declared only while tasks are on.** `offer_next_step(ask,
  button, title, prompt, cron?, found?, points?)` stores the one next step on
  the chat's open task, else on its own task that finished within the last
  hour, else, in a chat with no task of its own (Otto's, once the work went
  to an Expert), on the task it handed to another chat last
  (`from_session_id` is this chat) while that task is open and moved (was
  written) within the hour, or within the hour after it finished
  (`offered_step.task_for_step`). A handoff left open for days, waiting on a
  sign-in, never takes a step offered about something else. The work that came
  back in Otto's reply is often still open while its own chat's keeper
  runs, or waits at Needs you for a sign-in, so the step waits on it
  and shows on its pointer card, its own card and Home once it is Done. A
  cancelled task never takes one. Version-checked, with a
  `next_step_offered` event; a step the person already answered is not
  replaced. With no task to take it, the tool says to end the reply without
  an offer. The step is checked by
  `tasks/offered_step.py` (each field given and within its length, a
  repeat's cron valid and its button the server's words for it, and the ask,
  title and any button not the server's each one line a card may show,
  `words.card_line`, the question under 15 words, and none of them with a
  short form on `short_forms.py`'s list, such as PM, QA or KPI, with AM or
  PM after a time read as the clock; else the model is told which to write
  again), which level 3's step and a reply's repeat go through too.
  `card_line` itself is unchanged, since approval cards and onboarding's
  idea asks use it. In the same write, the Expert's
  conclusion goes on the task's result (`ExpertTaskResult.found`, one
  sentence of at most 140 characters, and `points`, up to three of at most
  100 each, in the result's JSON, no migration), its counts, files and
  result line kept. Bold and italic marks are taken off first, so "**My pick
  is Buffer.**" is kept as "My pick is Buffer.". Each is kept only as one
  plain line a card may show (`words.card_line`: no link, markup or second
  line, none of the words a card never shows, "agent", "job", "subtask",
  "sub-session" or "sandbox" among them, within its length; the sentence
  also holds no id, no name joined by an underscore and nothing the keeper
  would withhold, `conclusion.found_line`); one that is not is left out,
  the step is stored all the same, and the tool's answer names what was left
  out. The points keep the findings first, in the order given, then the
  first caveat, if any, three in all (`conclusion.ordered_points`); a caveat
  is a point that says how far the findings go ("not checked", where the
  prices, data or figures come from or what they are based on, "may
  change", or one that starts "Note" or "Keep in mind"). A finding that
  only holds a "not" ("Buffer does not support TikTok"), says where a thing
  itself came from or what it is based on ("Buffer is based on a
  per-channel price") or gives a date ("Pricing as of December 2026: $6")
  stays a finding. A call that gives neither leaves an
  earlier `found` and `points` as they are, and one with points but no
  usable sentence keeps the `found` the result has. The keeper's later
  writes carry them through (`outcomes.result_after`,
  `outcomes.finished_result`, level 3's result line) and never drop them;
  the keeper writes a `found` only for a finished task that has none (see
  "Level 3"). It is
  refused on every routine turn (one of
  `permissions.ROUTINE_SELF_ESCALATION_TOOLS`) and on any turn nobody is
  watching (`context.is_unattended_turn`): such a turn reads pages nobody
  sees it read, and a step it worded would become standing work at one
  click. `list_team_tasks()` lists every open task and those finished in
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
  prototype shows it under the expert's reply. While that first reply runs,
  the message is still live on the page under the stream's id: a start
  saved after every row the chat has loaded is a live typed message, the
  newest one before the live reply's to-do list (or before the end, with no
  list yet), as the server picks it, since a message can be sent mid-reply.
  So the card sits under its reply from the first render, not after an
  earlier reply. A task with no start message
  goes after the last row saved when it began. A start older than the loaded
  messages waits until they are paged in. A handed-out task's pointer card
  follows the reply whose `handoff_to_expert` or `delegate_to_expert` call
  opened the other chat; one no such call opened (a new hire's first task,
  sent from the hire card) goes after the last row saved when it began. A
  delegation's pointer shows as soon as the tool has sent the work, before
  the tool's answer is in the chat, placed by time until it is.
- **Live while a turn runs.** The newest open task takes the latest turn's
  to-do list (read from the turn's whole reply, even when a follow-up split
  it on screen), ticks forward only, the rule the keeper applies after the
  turn. The ticks a turn ends with stay, through the next turn too (a
  queued follow-up starts it at once), until the record changes or 25
  seconds pass, so no step goes back while the keeper writes; a later list
  only moves them on. An open task
  shows Working while the chat runs, except one that waits for the person's
  OK: nothing goes on without it, so it stays their call. A card that
  reads Working only because the chat runs (its record, as last read, still
  needs the person) says the step in progress or nothing, never the
  record's waiting line, as the server's own live line does. A card is live
  only while a reply runs (`replyRunning`: the reply streams, or the page
  is joining one the server runs), which ends with the reply's stream; the
  chat's status as the session or the task list last read it lags that end
  by a few seconds. Only while live does it pulse, move its step and say
  the person can leave; the message box's task chip pulses on the same
  signal. After the reply it reads Working, still, until the
  keeper decides; between turns it is still, whatever its status. A
  pointer card's dot pulses only while
  the other chat runs a turn. The chat reads its tasks again when a turn
  ends and every 2 seconds for 25 seconds after (there is no push from the
  keeper yet), and while a handed-out task is open every 5 seconds while
  that task's chat runs a turn, so its pointer's dot stops within seconds,
  else every 30 seconds.
- **Leaving.** A live card says the person can leave and where the result
  will be, as one plain grey line at its foot (body-sm, secondary tone, no
  box or icon): "You can leave. You'll get an email when it's ready." only
  when the chat's task list says Otto's task email can reach them
  (`email_reachable`, see "Whether the email can reach the person" under
  Otto's email), else "You can leave. It'll be on Home when I need you or
  when it's done." (the mock's words). Unknown (the list still loading, or
  no answer) counts as no. The card reads nothing else for it. The email is
  Otto's, so the line is not the Expert's promise.
- **Approvals.** A task waiting on approvals shows them in its card. One
  waiting approval asks its own question, as Home asks it ("OK to create a
  library folder “Client notes”?"); several are said in the keeper's words
  (`waiting_on`, "Your OK on 10 actions"), else by the first card's
  headline. Then comes the chat's own approval queue (same request, same
  answer path, with "always allow" and "let Otto judge"), named for the
  task, with its Expert asking, its headline an `h4` inside the card, and
  buttons that name the action ("Send it", "Don't send any"), which go
  under the headline when the row is narrow. The chat's queue below leaves
  out only the cards a shown task card asks for, waits for the task list
  before it shows any (also when the tasks flag answers after the cards
  have shown), and does not read a card that moved into a task card as
  answered. When the chat has gone on below an asking card, its end says so
  and offers "Go to the task"; it does the same for a finished task's next
  step until it is answered, naming the result file and quoting the
  Expert's question. A task whose card is on a page of older messages not
  loaded yet gets the same line at the end when it still matters: Stuck,
  finished with a next step offered, or finished with a result not seen
  yet ("Max finished “…”. report.md is ready."). "Go to the task" pages
  the older messages in until the card is there. Showing that last line
  marks the result seen, so the chat keeps it for the rest of the visit
  (`keepPointer`), and it does not vanish under the person when the
  re-read says seen. One waiting for an
  approval gets no line, as the chat's queue shows that approval, and one
  worked on in the running turn gets none either: the chip above the
  message box names it (see "One progress surface"). The line
  quotes the title and leaves out the full stop after one that ends in
  "?", "!" or the "…" of a trimmed title.
- **Seen.** Every chat surface that shows a finished task's result marks it
  seen (`POST /api/tasks/{id}/seen`) once it is at least partly on screen
  (`useSeenWhenShown`): the task's card, the end-of-chat line for a
  finished task, and the pointer card in the chat that handed the work out.
  Home marks it too (see Home). The write is idempotent, so two surfaces
  showing the same result cost at most two requests, and a seen result is
  neither "New" on Home nor emailed.
- **What the card says.** A task that needs the person for anything but an
  approval says so in its Expert's voice ("I need your answer.", "I need
  you to connect GitHub."). A sign-in asked during the reply reads Needs you
  at once on the card and the pointer, though the record still says
  Working, and the chat reads its tasks every 3 seconds while its running
  reply shows a sign-in, since the stream does not say what the task waits
  on. Once the running reply has ticked every step, the card and the chip
  read Working again before the next read, as the server does then
  (`helpers.cardStatus` over the live ticks). The pointer card in the chat that handed it
  out states the fact instead ("Waiting on your answer"), since an Expert
  speaks only in its own chat, and once the task is done it says "The
  result is in Max's chat." with the result's lead, and the one next step
  the task offers, answered from there too (a yes that starts a turn starts
  it in the task's own chat, which this chat does not follow). A stuck card names the action
  that failed ("… didn't work."), else what the task waits on, else the
  step it stopped at ("Stuck at: …"), never the title alone. A finished
  card carries the same result as Home's result card (`TaskResult`): no
  "Result" label; the sentence it leads with, the task view's `result_lead`
  (the Expert's conclusion, else its result line, else "I finished “…”."),
  in medium weight; up to three points as Home lists them ("What I found",
  none given, no list); the files as Home's quiet `surface-muted` rows with
  a secondary "Open" (`FileRow`), leaving out a file the reply right above
  the card already shows as a chip (one file row in the chat; Home's result
  card keeps every file); the counts of the answered actions
  ("Decided") under the lead and before the points, where Home puts its
  count line. A view without a lead leads with its result line,
  unless that is the plain one (`plain_result`: "Finished" and the files).
  The one next step closes the card, after the to-do list: Home's quiet
  row (`NextStepRow`) under a hairline, named by its question, a secondary
  button with the button's words and a ghost "Not now", never primary and
  with no face or tinted box of its own. Only a Working card with no
  steps says "No to-do list yet."; any other with none shows no to-do
  line. The list is labelled
  "To-do list" without the name when the name is long, and a list that
  cannot load says "Couldn't load this chat's tasks." with "Try again".
  The to-do list opens while a task works (unless it is long) and closes
  when the work ends (Done, Stuck or Scheduled) from Working or Needs you,
  so a card that finishes while the person watches looks as it does when
  they come back. It closes from Needs you too because an answer typed in
  the chat leaves the card on Needs you until the task's record catches
  up. A list the person opened or closed stays as they left it, and a
  stopped task always closes it. Moving into Needs you leaves it as it is.
  A screen reader hears the status as one line ("Status: Working",
  "Status: Needs you"), again when it changes.
- **One status mark.** The card's header ends with its status as a dot
  and a grey word, the StatusBadge pattern (`StatusMark`, in
  `ExpertTaskCard/components/`): Working with the action dot, pulsing
  only while a turn works on it; Needs you with the warning dot; Done
  with the success tick; Scheduled, Stuck and Stopped (any closed task)
  with a light grey dot. The four-stage track (Asked, Working, Your call,
  Done) is gone: it drew "Your call" as passed on a task that never asked.
  The pointer card in the chat that handed the work out shows the same
  mark. The notices carry no fill and no box: a scheduled task's next run
  is a plain grey line beside a grey repeat icon, a stuck task's reason is
  in the error tone on the words alone (with "Ask Max to try again"), a
  stopped task's notice is its grey icon and reason ("Stopped tracking",
  "Given to Sam") with its line and button straight on the card, and an
  answer that can't be confirmed is grey text beside a warning dot. The
  live line's dot and the step in progress use the same small dots
  (`TaskStatusDot`): the step in progress is the action dot, never brand.
  The card's title is its h3 in the `h5` heading look (Poppins, as the
  mock), with "Max, Account Executive" under it. Every mark is listed in
  "Colour and status marks" below.
- **Holding the chat's end.** The chat's scroll area holds a thread at its
  end a frame late, so task cards that grow while it is held there (a task
  finishing with its result and next step) move the scroll by their own
  growth in the same commit (`useHoldEndThroughResize`, a layout effect,
  with a ResizeObserver for growth from inside a card). The reply below
  stays still and the browser counts no layout shift for it; anything that
  grew further down is still brought into view by the scroll area. A
  person who scrolled up is left where they are.
- **A later update quotes the start.** The server does not mark an
  expert's update, so the chat tells it from the saved rows: an expert reply
  whose turn the person did not start by typing (the row before it is an
  answered approval's wake or result, it opens with a background result, or
  it follows another reply directly, as a scheduled turn does) quotes its
  task's start message when the person has written since the task started.
  The task is the one whose approval was answered, else the newest one
  started before the update and not finished before it. Picking the quote pages older messages in,
  scrolls to the start and marks it and the card for a moment, and moves
  focus to the card. A start not paged in yet is quoted from the task
  list's `start_text`; a task that did not start from a message quotes its
  title.
  The quote sits on the muted paper (`surface-muted`) with a grey rule down
  its left side, as the mock's quoted update.
- **Moving a task.** A task given to someone else is cancelled and its new
  task begins the moment it closed, so the new owner's pointer takes the old
  card's place. A closed card says why it closed (stopped, given to whom,
  or cancelled) from the task list's `cancel_reason` and `moved_to`, so a
  card stale in another tab says what really happened once the list is
  read again, and no card reads its task's log. A task that repeats on a schedule is not
  offered to anyone else, as the server refuses that move. After any action
  every task list is read again (both chats' and Home's), and focus goes to
  the card that shows the outcome when the control that had it is gone. A
  task given to someone else or tracked again also reads the sidebar's
  chats again, so it lists the chat that holds the task now. The pointer
  card has the task card's width and order: the status, then the step.
- **Tracking.** A plain chat offers no way to track it, as in the
  prototype; a stopped card offers "Track this chat" again. In the chat
  that handed the work out (Otto's), a stopped pointer offers "Track it":
  it tracks the Expert's chat again from there (`from_session_id`), and
  the new task's pointer takes the stopped card's place. When that chat
  has an open task of its own already (tracked there, or a new to-do
  list), that task's pointer takes the stopped card's place instead. Only
  when that task was handed out from another chat already does a message
  say "Max's chat is tracked already", and nothing changes here.
- **Trying a stuck step again.** "Ask Max to try again" picks the task back
  up through the chat's continue route (`ChatTasks/continueTask.ts`, which
  Home's "Try that step again" shares), never as a message from the
  person: a chat already working counts as on its way, and a usage limit
  or a connection that can't pick up says so and starts nothing. It sends
  `reason: "try_again"`, so the chat gets its own note ("Try again: pick the
  task up from the step that didn't work.") rather than Keep going's; with
  no reason the route sends Keep going's note as before.
- **Links.** `/home?sessionId=<chat>#task-<id>` (Home, and the chat's
  pointer and moved cards) scrolls to that card once the chat's tasks are in
  and the chat has settled, showing the card's loading shape until then.
  In-app links go straight to `/home`, where the chat lives: `/copilot`
  sends there with a redirect that drops the hash on an in-app move. Otto's
  email keeps its `/copilot?…` link, since a page load keeps the hash
  across the redirect (and the page puts it back from the query if signing
  in lost it). In-app links skip Next's own scroll on arrival
  (`scroll: false`), which would scroll an already drawn card into view
  first. A jump first lets go of the chat's hold on its end, so it is not
  pulled back down, then scrolls only the chat's own scroll area, by
  offset, never `scrollIntoView` (which also scrolled the hidden-overflow
  wrapper around it, leaving the chat pushed up over a blank pane): the
  card's top lands where the chat's first message sits, under the
  Expert's header chip (smoothly, or at once under reduced motion). The
  windowed transcript is asked to bring a row in only when it is not on
  the page. With tasks on, the scroll area is `relative`, so screen-reader
  text and other positioned rows inside it cannot make that wrapper
  scrollable, and the header chip sits at `top-2`, clear of that room. A
  task waiting on the person's answer lands on the open question instead
  (the newest `data-chat-ask` in the chat: a clarifying question or an app
  to connect in `ChainActionCard`, or an Expert's open opening question,
  marked with tasks on only); one waiting on an approval lands on its card,
  which holds it. The jump moves focus to what it landed on and marks it
  and the card with a grey outline (`border-strong`) that fades after a
  moment, also while the card has keyboard focus.
- **Who the answers went to.** With tasks on, the line an answered approval
  leaves in the chat ("Approval answered: … Results sent to Max. … Declined;
  nothing was sent to Max.") and the notes under a held call's row ("Nothing
  has run yet. Max carried on without it.") name the chat's own Expert, and
  Otto in his own chat (`ChatMessagesContainer/ChatCopyContext.ts`,
  `chatAnswerer`). While the Expert's name loads, or for an Expert the
  roster no longer has, they name no one ("Result sent.", "Declined; nothing
  was sent."). With tasks off, and in a shared chat, they say Otto, as on
  dev.
- **A to-do list's items are steps.** With tasks on, a chain's heading names
  a to-do list as "Updating the steps…" and "Updated the steps" (and
  "Failed while updating the steps"), and a settled chain's heading says
  "updated the steps" (`ToolChain/stepsWords.ts`, reading `tasksOn` from
  `ChatCopyContext`). With tasks off they say "tasks" as on dev. A settled
  chain that offered a next step says "offered a next step", never the team
  category's "changed the team" (`summaryWords`; the tool is offered only
  with tasks on).
- **One progress surface.** With tasks on, a task's progress shows in one
  place, its card. The bar above the message box (`TaskProgressBar`, and
  its "All tasks complete") never shows, whatever `TASK_PROGRESS_BAR`
  says; in its place a chip (`ChatTasks/components/TaskChip/`) names the
  chat's newest open task with the count its card shows ("Follow up on 10
  open quotes: 1 of 3 done", from the same steps: the record with the
  running turn's ticks over it), beside the same status dot as the card's
  mark. A task that needs the person says so in words instead of its count
  ("Follow up on 10 open quotes: needs you"), as the dot says nothing
  aloud. With no open task there is no chip. Below lg, where the files and
  integrations tab sits on the message box's top edge, the chip goes above
  the tab and leaves room under itself for it (`withTab`), so the tab
  still lands on the message box. Picking it goes to the card,
  paging older messages in when the card is not loaded yet, as "Go to the
  task" does. The chip and the transcript are siblings in `ChatContainer`,
  so the transcript's tasks hand the chip to the composer through a small
  store (`ChatTasks/taskChipStore.ts`, by chat), and a pick goes back the
  same way rather than through the `#task-` hash, which fires nothing when
  the same chip is picked twice; a side panel's chat never writes one. The
  reply's own to-do call is not a row of its chain (`hasNoStepsBody`, read
  by `ToolChain`'s shown rows): its list is the card's steps. A chain of
  that call alone draws nothing, and a mixed chain's heading still names it
  ("Updated the steps, searched the web"). With tasks off the bar and the
  row are as on dev.
- **Tool rows name the outcome.** With tasks on, no row of the tool chain,
  no card under it, and no line around the composer says "subtask",
  "sub-session", "block" or "sandbox", quotes a prompt, or shows an id.
  The rule: a row names what happened ("Ran "Send Email"", "Finished a
  part of the task: "Find the right person"") and a thing by the name the
  customer knows it by. A part of the task (`run_sub_session`, and the
  SDK's own helper runs `Agent`, `Task` and `TaskOutput`) is named by its
  `title` argument (the SDK's short `description`), and only when it reads
  plain (`GenericTool/subWorkWords.ts::plainTitle`: at most 8 words and 60
  characters, no id, code, tool name or platform word); otherwise the row
  names no title ("Starting a part of the task"). Its prompt is never
  shown, in the row or in the card under a running one. The words, by
  place:
  - The chain's rows (`ToolChain/toolCatalog.tasksOn.ts`, read by
    `getCatalogLabel` with `tasksOn`): `find_block` "Looking for what can
    help with" / "Looked for what can help with" and its query (with no
    query, "Looking for what can help" / "Found what can help");
    `run_sub_session` "Starting a part of the
    task:" / "Finished a part of the task:" and its title;
    `get_sub_session_result` "Checking on a part of the task" / "Caught up
    on a part of the task"; `run_block` and `run_capability` "Running" /
    "Ran" and the step's name, "Running a step" / "Ran a step" with no name
    (never the capability's id); `continue_run_block` and
    `resume_capability` "Continuing" / "Continued", or "Continuing a step"
    / "Continued a step"; `describe_capability` "Reading how a step
    works". A settled chain that ran one says "ran steps"
    (`stepsWords.ts::TASKS_ON_SUMMARY`). The live view of a part of the
    task and a held call's settled row use the same words.
  - The generic row (`GenericTool/helpers.ts::getAnimationText`):
    "Working on "…"" or "Starting a part of the task", "Started "…" in the
    background", "A part of the task is still running", "Finished "…"" or
    "Finished a part of the task", "Checking on a part of the task", "A
    part of the task came back", "A part of the task was stopped", "A part
    of the task failed". Its accordion says the same and describes the
    part by its title, never by its `agentId`
    (`GenericTool/subWorkAccordion.tsx`).
  - The cards (`ToolChain/cardWords.ts`): a workflow preview counts "4
    steps"; a part of the task, waited on or in the background, is "A part
    of the task" (a delegated or handed-off teammate's card whose Expert is
    not known yet stays "Expert"), its Stop button is "Stop this part of
    the task" ("Could not stop this
    part of the task" when it fails), and its link is "Open its chat"; an
    unnamed step is "A step"; a built-in step's chip is "built-in". Block
    names stay as they are: root AGENTS.md keeps block names, categories
    and descriptions for a product decision.
  - Outside the thread, from the flag itself: Ask first reads "Asks before
    every edit or outside action. Reading, research and notes in its own
    workspace run without asking." in the composer and on the Team page,
    as the gate runs only reads and workspace work in Ask first
    (`gate/policy.py`; starting a part of the task, messaging a chat or
    scheduling asks); the limit on running work's toast reads "Too many
    tasks are running" with "Wait for one of your tasks to finish, then
    try again." when the account's own cap refused it, and "Couldn't start
    this right now" with "Please try again in a few minutes." when the
    platform's own limit did or the count could not be read (told apart by
    the server's words, "on your account"), never the server's message,
    which names sandboxes and how many may run; a desktop that did not
    start reads "The computer did not start. Try again in a moment."
  With tasks off, and in a shared chat, every one of these reads as on
  dev. Known gaps: a row's expanded detail is the tool's raw result, shared
  by every tool, and can hold ids; `delegate_to_expert`,
  `handoff_to_expert` and `message_session` rows still quote their
  message and say "teammate" or "session"; a desktop refused by the
  server (a 429) shows the server's own words, which for the sandbox limit
  name sandboxes.
- **Notes from another chat.** With tasks on, a message another chat sent
  (Otto's hand-over, a teammate's delegated work, a message one chat sends
  another: a user row whose metadata carries `from_session_id`, or the
  opening row of a thread a delegation opened) shows as its sender's note
  (`ChatMessagesContainer/components/SenderNote/`), not as the person's
  bubble: left-aligned with no fill, the sender's face, "Note from Otto",
  "Open Otto's chat" (a link to the chat it came from), and the message
  under a thin rule, with Copy as its only action. The "Sent from" pill is
  not shown with it; with tasks off, and in a shared chat, the bubble and
  the pill stay as on dev. Known gaps: the chat's minimap still lists the
  row as a prompt, and a delegation's "[Context: …]" block shows inside the
  note, as it did in the bubble.
- **The opening row of a chat opened mid-turn.** A hand-over's row is
  written as the Expert's first turn starts, so a read of the new chat taken
  just before (Otto's chat reads it once as it opens it) shows the turn
  running over no rows. A page opened from that cached read follows the turn
  from the hand-over's own sequence; once the stream names the turn's
  checkpoint (in a trimmed stream's 409 or in the stream itself), the
  runtime (`copilot/stream/turnRuntime.ts`, `fitTailToTurnStart`) gives the
  rows before it back to the history, so the note shows. Before, it showed
  neither as a note nor as a bubble until the page was opened again. The
  runtime is shared, so the chat binds `tasksOn` to it and the fix runs only
  with tasks on; with tasks off the tail is claimed as on dev.

## The tasks API

`backend/api/features/tasks/`, mounted at `/api/tasks`. Every route answers
404 while tasks are off for the user, before any task is read, and reaches only
the user's own tasks and chats: another user's id reads as missing. Home's
existing `/api/home` dashboard is a separate route and is unchanged.

- **Reads.** `GET /chat/{session_id}` (the chat's tasks and the tasks it
  handed out, for the pointer card), `GET /{task_id}` (one task and its newest
  50 events), `GET /home` (the feed). An open task's `live_status` shows
  WORKING while its chat runs or has queued a turn, or while it carries
  answers in flight (below), and CANCELLED when its chat was archived. A
  task stored WORKING whose record waits on a sign-in with a step still open
  (written during the reply, see "What starts a task", also in a reply that
  follows an answer to an earlier wait) shows NEEDS_YOU, even while its chat
  runs: nothing it needs the account for runs until the person connects it
  (`sign_ins.asked_during_the_reply`). Its `standing` is then the "Waiting
  on you to connect GitHub" line.
  `chat_running` says whether its chat runs or has queued a turn now,
  whatever the status, since that is the only time the task is worked on;
  the chat's card and the pointer card are live only then.
- **In motion.** `in_motion` lists the open tasks being worked on now: those
  whose `live_status` is WORKING (stored as working, their chat running or
  holding a queued turn, or carrying answers in flight, below), most recently
  updated first, at most 20, from the views the feed already reads.
  `summary.working` counts all of them. A task that waits on the person is a
  card under Needs you and a stuck one is its card, so neither is in motion
  unless its chat runs a turn, when it asks nothing.
- **Every week.** `scheduled` lists the open tasks whose `live_status` is
  SCHEDULED as `ScheduledTaskView`s, the next to run first, each with
  `weeks_in_a_row`: the calendar weeks (Monday to Sunday) in a row with a
  delivered run, counted back from the week of the latest one when that is
  this week or last, else 0; a week with two runs counts once. Weeks are read
  in the schedule's time zone (the task's cadence, from the scheduler or the
  routine's own row), else UTC. The runs are the task's `delivered` events
  (see "The keeper"), read for Home only, in one read of the scheduled
  tasks' last 26 weeks (`expert_task_reads.list_deliveries`, on the
  `(taskId, seq)` index); a failed read costs only the weeks. Counting
  starts with the first delivered event: a repeat set up before shows 0
  until it has delivered again.
- **Answers in flight.** An answer flips its approval cards (or closes the
  chat's question) at once, but the task record changes only at the
  keeper's write after the Expert's next reply. In between, the record still
  says NEEDS_YOU and "Your OK on 5 actions", and a feed built from it alone
  asked "I need your OK in the chat." for an OK already given
  (`answered.answers_in_flight`). So a task stored NEEDS_YOU that waits on
  approvals, has no card still waiting and no open question in its chat, and
  has at least one approval link the keeper has not read an answer for whose
  card was approved or declined for the link's own call, carries those
  answers; so does one that waits on the chat's question once the question
  is closed and the chat has changed since the keeper last read it
  (`TaskChat.updated_at` after the task's `last_turn_at`): an Expert's
  opening question card never opens a question on the chat, so a chat with
  none may simply not be answered yet. It reads WORKING, and `TaskView.answered` holds the counts and
  the line its `standing` shows meanwhile (`card_copy.answered_line`): "3
  approved. Nadia is on it.", "None approved. Nadia is carrying on without
  them." ("without it" for one), or "Nadia has your answer." for a question;
  with no name loaded, the name's sentence is left out. Nothing is written
  back. It holds while the chat runs a turn, or for `ANSWER_GRACE` (2
  minutes) after the later of the newest answer and the chat's last status
  change (`ChatSession.updatedAt`, read as `TaskChat.updated_at`), so a wake
  that never started (the running cap, a refusal) reads as before once the
  grace is over. The answered cards come from the same review read as the
  waiting ones (`view_reads._linked_reviews`). The turn an answer starts
  spends each card as it runs the held call (the gate's delete), usually
  within a second of the answer and long before the keeper reads the reply,
  so a link whose card is gone reads its answer from the rows the gate wrote
  into the chat after the keeper's read point: the task's `last_sequence`,
  the last row the keeper read (while it has read none, every row counts;
  `answered.read_point`). Not `last_turn_at`: the keeper reads up to
  the turn's end and stamps its write only after its levels ran, so an
  answer given meanwhile lands between the two. They are read only for
  tasks with such a link, in one query over each chat's range of the
  `(sessionId, sequence)` index (`expert_task_reads.get_gate_answer_rows`):
  the call's result row (`held_call`, outcome `approved` or `unknown`
  counts as approved, `rejected` as declined, `expired` and `closed` not at
  all), and until it lands the wake (`held_calls_answered`), which counts
  nothing and reads "Nadia has your answer.". When the card read fails, any
  card could still wait, so that read carries no answer and reads no gate
  rows; the task keeps its plain ask. Home's
  `summary.carrying_on` counts the open tasks carrying answers, and Home
  reads the feed every 5 seconds while it is above 0. The review route, the
  wake, the keeper and Otto's email are unchanged (the email already counts
  only cards still waiting).
- **Whether the email can reach the person.** `GET /chat/{session_id}`
  also answers `email_reachable`, which the chat's card reads for its leave
  line (see "Whether the email can reach the person" under Otto's email).
- **Plain words.** A record with no words yet reads with the ones the keeper
  writes (`views.shown_standing`, `views.shown_result`): an open task with no
  standing line (a row from before the keeper wrote one) shows
  `words.fallback_standing`, and a DONE task with no result line shows
  `words.fallback_result` ("Finished" and the files it saved), its counts
  kept. Nothing is written back. A closed task has no standing line, and only
  a DONE task gets a result line. A task that reads as working only because
  its chat runs a turn (its record waits on a sign-in, a pause or
  approvals, or is stuck) shows the step in progress as its `standing`
  (`views.live_standing`), never the stored "Waiting on ..." line, which no
  card asks while the chat runs; one carrying answers in flight shows the
  answered line. `plain_result` says when a DONE task's
  result line is the plain one, which says nothing the file rows and counts
  do not, so the chat's card leaves it out (Otto's email makes the same
  check). A finished task's `result_lead` is the words its result leads
  with, on Home's result card (its `ask`) and on the chat's card alike, from
  one helper (`card_copy.result_lead`), so the two never lead with different
  words: the Expert's conclusion (`result.found`: its own, level 3's or
  the sentence in its finishing reply that states the result, see "Level
  3"), else the result line a model wrote, else, with only the plain line, "I
  finished “<title>”.", and the files and counts go under it. A task that is
  not DONE has none. A title's own closing full stop goes outside the
  quote, and a title that ends in "?", "!" or the "…" of a trimmed title
  gets none (`card_copy.result_ask`). The chat's end-of-chat pointer and
  Otto's email quote a title the same way.
- **The feed in a fixed number of reads.** The tasks that ask (NEEDS_YOU and
  STUCK, at most 500, the longest waiting first), the working and scheduled
  tasks (at most 100, newest first), the 50 newest finished, the week's
  finished count, the team, the old Home's "Needs you" rows
  (`home.service.build_attention_items`: experts, approvals, credits,
  questions, paused chats, and schedules only when credits are out), then in
  bulk: every task's links, every task's chat (status, archived, open
  question), the waiting approval cards that are linked, and the scheduler
  and the delivered runs only when a task is scheduled. The billing trial
  (`get_subscription_trial`) is read alongside the tasks, and in a trial's
  last day so are the receipt's counts and lists (up to 50 finished and 50
  scheduled, whose views share the bulk reads above). Ideas are read only on
  a quiet day (no card that asks or brings a new result, no Needs you row)
  or for a receipt with nothing done. A feed of 50 open tasks makes the same reads as one with a single
  task. Code: `sources.py` reads the tasks, `receipt.py` the receipt's,
  `view_reads.py` what their views need besides them.
- **Needs you rows.** `attention` holds the old Home's rows that no card
  shows (`feed.not_on_cards`): an approval card no task holds (one the keeper
  has not linked yet, or one in a thread with no task) as
  `approval-<review id>`, a question no task card asks, an expert paused or
  still to set up, a paused scheduled chat, and credits running out. An
  approval or a question a card already shows is left out.
- **Cards.** One card per ask: grouped approvals (same task, same subject,
  same park turn; never across tasks), a question, a sign-in (`setup`), a
  stuck task, a result. A sign-in card names the app and what the
  Expert needs it for, the step it is on when that starts with something to
  do (`card_copy.setup_ask`: "Connect Reddit so I can read new posts?", else
  "Connect GitHub so I can go on?"), and says "I'm waiting on it."; one that
  names no app asks "Can you connect the account I need?". No sign-in card
  shows beside a full set of ticked steps. One approval asks its own headline ("OK to
  create a library folder “Client notes”?"); a group names what it holds when
  the gate's table has a grouped wording for the tool
  (`gate/headline.group_ask`, looked up by the tool's name: "OK to create
  these 10 library folders?"), else asks for the one thing its cards share
  or the ask as it reads alone, counted ("OK to run “Gmail Send”, all
  3?"; see "The words a card asks in" under Approvals). Order: what needs the person, the
  card holding up the most other waiting items first (approvals behind an
  open question in the same chat; the expert's other tasks waiting on a
  sign-in), then the oldest, skipped ones behind the rest, still shown and
  marked; then new results, newest first; then results already seen,
  newest first.
  A task whose chat runs a turn asks nothing, but for a sign-in asked during
  that turn.
- **A question card leads with the question.** Its headline is the
  question as the Expert asked it, the first when it asked several, and the
  card is answered in the chat ("Answer in the chat"). The chat's stored
  question cannot always say it: an opening question card stores none, and
  several asked together are stored joined by "; ". For those chats only,
  Home reads each chat's newest asking tool row (an opening question card
  or `ask_question`'s; `data/expert_task_questions.py`, one query) and leads
  with its first question. When that read fails or finds nothing, the card
  says "I need your answer in the chat.".
- **A seen result stays for the day.** A result is a card until it is
  seen, and then for the rest of the day it finished in: the feed sends
  seen results that finished in the last 26 hours (the longest calendar
  day anywhere is 25), and Home keeps those that finished on the browser's
  today. A task closed with nothing to show (seen the moment it finished)
  is never a card. A seen result is news to nobody: it is not counted in
  `summary.new_results` or the team row's new results, and a day whose only
  cards are seen results is still a quiet day.
- **Skip** marks the task and sends its card to the back until its chat's
  next turn; the task still waits and nothing else about it changes.
- **The team row** has Otto and each hired expert with one state, the
  first that applies of needs you, new result, working, scheduled (with the
  next run) and ready, counted from the same cards and tasks, so the row and
  the cards agree. A working member's line is their newest working task's
  standing line; for a task carrying answers in flight it is the answered
  line, and for one working only because its chat runs (its record still
  waits on the person or is stuck), the step in progress. The row puts needs you first, then new result, then
  working, as the cards come; scheduled and ready keep the roster's order.
  Each Expert carries the `job_title` the rest of the product shows.
- **Quiet day.** With no card that asks or brings a new result, and no
  "Needs you" row, the feed carries one
  idea (the first open suggested task, asked in the expert's voice) and up to
  three more behind "Another idea". `HomeIdea.ask` is the sentence stored with
  the idea, as written, else one worded from its title; `HomeIdea.gets` is
  what the customer will get, empty when none was stored (see Starter
  tasks).
- **Acts.** `skip`, `seen`, `stop-tracking` (cancelled, reason "untracked"),
  `track` (a chat becomes a TRACKED task; with `from_session_id`, another of
  the person's chats that is not archived and not the chat itself, the task
  shows there as a pointer; tracking again after a stop starts a new task),
  `answer` (below), `reassign` (a new chat for the
  other expert, handed over from the task's chat or from the chat that handed
  it out, so that chat's pointer follows the work; a message saying where the
  task stands is sent there as the person's, in paragraphs (the title, where
  it stands unless that repeats the title or a step, and the steps so far,
  `reassign.handover_message`); done steps carry over; the old
  task is cancelled with a `reassigned` event), `next-step`. Each is one
  version-checked write with its event.
- **The next step.** Yes with a cadence: a routine for the same expert,
  switched on and pinned to the chat, and a new SCHEDULED task linked to it.
  The model worded the step, so the routine is granted none of the person's
  connected accounts until they grant it (its own setting), and its turns run
  under the chat's own filter (a builder chat's blocked tools stay blocked),
  as a routine `schedule_routine` sets up runs under its turn's. Its button
  is the server's words for the cron (`tasks/cadence.py`: "Yes, every
  weekday at 9:00 AM", on the 12-hour clock the cards use, with short day
  names when the long ones do not fit, or "Yes, repeat on a schedule" for a
  shape they cannot name), whatever the model wrote, so a click never sets
  up a repeat the button did not name.
  Yes without one: the words of the button the person clicked are sent to
  the same chat the way the chat API sends a message (same admission; a
  running turn takes it as the next message; at the running cap it waits in
  the turn queue) and a new STARTER task records it. The step's prompt is
  the model's own words, which the card does not show, so it never goes out
  as the person's message; the expert reads its own offer earlier in the
  chat, as when someone answers "yes" to an offer in text. The answer is
  claimed once on the task, so a double click starts one thing; when
  starting it fails the step is offered again.
- **Answering a question on Home.** A question the chat asked as one
  question with choices keeps them on the chat's stored question
  (`PendingQuestion.options`, `allow_multiple`; a question stored before
  they existed reads with none), and its Home card carries them.
  `POST /{task_id}/answer` with the pick and the card's `created_at` sends
  the pick to the chat as the person's message, in the words the chat's own
  question card sends (`**Here are my answers:**` and the question quoted),
  through the same admission as the chat API (`chat_send.send_to_chat`),
  once per question and pick. Its message carries the mark `home_answer`,
  which the keeper reads, so the answer counts as given on Home (see
  "Measuring it"). The chat treats it as the person's own message: when it
  waits behind a running turn and the person presses Stop, the chat gives
  it back with what they typed (the cancel route's `discarded_messages`,
  put back in the composer), since Home has already closed the question.
  What other chats send carries metadata too and is not given back. A
  question answered or asked again since the card was read is refused as
  "already answered" (Home then says "Answered elsewhere"); several
  questions, several picks or no choices are answered in the chat. Times
  are compared to the millisecond, as a browser holds them. Once the pick
  is sent, the question is closed (only if it is still
  the one answered): the answer can wait a while for its turn, and until
  then Home would offer the same question again and take a second pick. An
  Expert that asks again before the person answers has the new question
  parked without choices, since the chat's card answers both together. The chat session response still sends the question as text and
  time only; the choices stay with the tasks API.
- **What a pick decides on.** A question card with choices carries
  `context`: what the Expert wrote since the person last wrote in the chat
  (the turn that asked), read for Home in one query for the chats asking
  such a question. A pick should never be made blind: an Expert asking
  "OK to send this?" shows the draft first, so Home shows it too. Only the
  newest 12 of those messages are read, each up to 4,000 characters; one
  more message is read to tell whether it wrote more than that (a turn
  that writes the draft and then a short line between each of many tool
  calls writes a message for each line). When that text is longer than
  the card shows (2,000 characters), is missing older messages or the end
  of one, or could not be read, the card offers no choices and the answer
  route refuses a pick; the chat answers it.
- **Why a task closed and how it started.** Every `TaskView` has
  `cancel_reason` ("untracked", "reassigned", "expert_reset" or "archived";
  null for one that did not close that way or whose log does not say),
  `moved_to` for a task given to someone else (the new task, its chat and
  its Expert) and `start_text` (the message it started from, without the
  server's context, on one line and at most 200 characters). Each list
  reads them in bulk: one read of the cancelled tasks' close events, one of
  the start messages, whatever the number of tasks; a failure of either
  costs only those fields. Home reads no start messages (only the chat
  quotes them), so its `start_text` is null. A stopped task whose chat was
  archived since says "archived": tracking it again needs the chat.
- **Tracking again.** A chat tracked again in its own chat after tracking
  was stopped keeps the chat it was handed out from, while that chat is
  still the person's and open, so the pointer comes back there. "Track it"
  from the handing chat on a chat that already has an open task of its own
  (tracked there, or a new to-do list) records the handing chat on that
  task when it was handed out from no chat, and its pointer takes the
  stopped one's place. A task handed out from another chat already keeps
  that chat, and the response's `from_session_id` names it, which the
  handing chat reads as tracked already.
- **The team row's line.** A working member's `line` says what their most
  recently updated working task is doing: its view's `standing` ("Found 9
  of 15"), which for a task waiting on the person, or stuck, that reads as
  working while its chat runs is the step in progress (above), so the team
  row and In motion say the same. For the teammate's sheet, `working_tasks`
  lists every task they work on now, most recently updated first, each with
  its title, chat and that same line.
- **Not yet.** The card for a next step shows its ask and button; the prompt behind a repeat
  (`next_step.prompt`, which the task view carries) is not shown yet.

## The trial-end receipt

In the last day of a trial, Home leads with a receipt from Otto: what the
trial added up to, before the card is charged. With tasks off, or on any
other day, Home is as it always is.

- **When it shows.** The feed's `receipt` is set only while the trial runs
  with a card on file, will charge it when it ends (not cancelled, not paid
  already) and ends within 24 hours. The trial, its end and the plan that
  starts then come from the same billing record the billing page reads
  (`get_subscription_trial`); the price is the trial's accepted offer, never
  a number in the code. A cancelled trial gets no receipt: the card will not
  be charged, and the billing page already says when access ends. A failed
  billing read costs the receipt, never the feed.
- **What it counts.** On the server, from the task records over the trial:
  tasks finished since the trial started, tasks that run on a schedule now
  (a task in an archived chat runs no more, so it does not count), tasks
  started, and whether the team has ever had a task (before the trial too).
  The rows come with the counts, up to 50 of each: the newest finished
  first, and the scheduled ones in the order they were set up. Each
  scheduled row carries its crons and their time zone, read from the same
  scheduler read that gives its next run. When the scheduler cannot be
  read, a task set up as a routine takes its crons from the routine's own
  row (switched on, read through its owner) in the person's time zone, the
  one its jobs were made in; it then has no next run, and a follow-up,
  which has no row of its own, has no cadence either. The counts go past
  the rows. Code: `backend/api/features/tasks/receipt.py` and
  `cadences.py`, reads in `backend/data/expert_task_reads.py`.
- **Left out on purpose.** "Decisions you made": a question answered in the
  chat leaves no task record, so a count from approvals alone would be short.
  "Apps connected": a saved connection carries no time it was made, so none
  can be counted for the trial. Both come back when the records can count
  them truthfully.
- **A week with work.** Anything finished, or anything on a schedule: a
  trial whose only work is a daily digest did run, so it gets the receipt
  with "Tasks finished 0", not a starter. "Your first week with the team" (or
  "Your trial with the team" for a trial that is not a week), the end and
  the plan from billing, the two counts, "Keep my team", and "Change plan or
  cancel", which goes to the billing page where the plan and the existing
  cancel flow live. Beside it, "What the team finished" (the newest eight,
  in the order they finished, each with its day) and "Runs on its own from
  now on" (the first eight, each with how often it runs, such as "Every
  weekday at 9:00 AM"; with no cadence to read, its next run, else "Runs on
  its own");
  each row opens the task's card in its chat. When there are more, "See all
  25 finished tasks" and "See all 12 always-on tasks" open the receipt's own
  lists ("Finished during your trial", "Always on"); past the 50 sent they
  say "See the newest 50" and the sheet says "The newest 50 of 60."
- **Below 580 px** the work pane is hidden. The links under the team row
  count what the receipt counts ("9 tasks finished during your trial", "2
  always-on tasks") and open the same receipt lists, so the card and the
  links never disagree. Once the receipt is set aside they go back to the
  feed's week and its always-on list. They use the body grey, not the
  quieter one, which reads under 4.5:1 at their size.
- **A week with nothing done.** Nothing finished and nothing repeats: "The
  team hasn't had a real task yet" for a team that never had one, "The team
  hasn't finished a task during your trial" for one that had (before the
  trial, or started during it). One line, one starter task (the first open
  suggested task, started the way Home starts any idea), and the same way to
  cancel. With no suggestion left, the button addresses the message box to
  Otto. While a task is being worked on, the card says so ("Max is on a task
  now. You'll see it here when it's done."), offers no second task, and
  offers "Keep my team" instead. The same goes for a task that waits on the
  person (an approval, a question, a sign-in or a stuck step), which is
  common for a first task: the heading names who waits ("Max needs you
  before a task can finish.", or "Max and Remy need you on 2 things before
  the work can finish."), no second task is offered, and "Show what needs
  you" sits under the buttons.
- **When the trial ends.** "Tomorrow", "today at 9:30 PM", or, on the night
  the clocks change, the date ("Mon, Mar 9 at 12:10 AM"), read on the
  person's own calendar as the trial card reads it.
- **Keeping the team.** "Keep my team" says "Nothing else to do. Your plan
  starts tomorrow." (or today), or only "Your plan starts tomorrow." when a
  card waits behind the receipt, and Home carries on as usual. The answer is
  kept for that trial in the browser (`home.trialReceipt.kept`), so the
  receipt does not come back on the next visit.
- **What waits behind it.** While the receipt leads, the cards behind it
  wait, none is marked seen, and the rows under it read "Needs you" (no card
  above asks anything). In a week with work the heading says how many wait
  ("1 thing needs you after this."); in a week with nothing finished it
  names who they wait on (above). "Show what needs you" lets them through
  for this visit only: nothing was decided about the plan, so nothing is
  kept and the receipt leads again next time.

## Home

Code: `home/components/HomeTasks/` draws the cards from a plain view model;
`home/components/HomeTasksFeed/` reads `GET /api/tasks/home`, maps it onto
that model and answers through the API. With tasks off Home is today's Home
and asks for no tasks.

- **The layout.** The top of Home (greeting and message box) is unchanged.
  Under it, a heading that sums up the page in one sentence, then four
  sections in a fixed order, each a `HomeSection` (an h3 in the `h5` style
  with a grey count) and each left out when it has nothing in it:
  - **Needs you** ("1"): one decision at a time (the decision card, below),
    the card stepper beside the section's title (`NeedsYouSection`), then
    the old Home's rows (approvals
    from workflows, paused Experts, credits) in one card under it
    (`FeedAttention`, which has no heading of its own). The count is the
    decisions plus those rows. The decision sits in the grid Ready for you
    uses (`CARD_GRID`): a card with work beside its ask spans both columns,
    and one with nothing on its right takes one, as a lone result does, so
    no card is stretched across Home with an empty half.
  - **Ready for you** ("2 new"): every new result at once, then the results
    already seen that finished today, without "New" (`ReadyForYouSection`),
    one card per result in a grid, two columns from 780 px of Home's width
    and one below (the result card, below). Each cell is its own size
    container. The count says how many are new, and is left out when none
    is.
  - **In motion** ("3 tasks"): one row per task being worked on
    (`InMotionList`, from the feed's `in_motion`): the Expert's face, the
    title, one plain line and, when the task has steps, a meter
    (`ProgressMeter`: a 4px track in the separator grey with the action fill,
    "1 of 5 done" under it in muted tabular numbers, from `steps_done` and
    `steps_total`, the same count the chat's card and chip give the task; no steps, no meter; the fill does not slide under reduced
    motion, through the `Progress` atom's opt-in `motion="still"`). The line is the answer the task
    carries ("3 approved. Max is on it."), else the step it is on, quoted by
    the quote rule ("Max is on “Read last month's signups”."), else "Max is
    working on it.". A task whose decision is still on the page is left out
    (it shows under Needs you), and an ask answered on this page shows here
    with what the answer said until a read lists its task. The whole row
    opens the task's chat at its card. Below 580 px of Home's width the
    meter and its count go under the words, as wide as them, and the title
    holds to two lines.
  - **Every week** ("2 tasks run on their own"): the scheduled tasks as the
    same rows (`EveryWeekList`): "Riley. Runs on its own." (or its standing
    line), plus "Delivered 3 weeks in a row." only when `weeks_in_a_row` is 2
    or more, and the next run in grey at the end of the row ("Today, 8:00
    AM" on the day, "Fri, 8:00 AM" within the week, "Dec 14, 8:00 AM" past
    it; nothing when it is not known). Every next run on Home is worded so
    (`timeHelpers.runText`): the team row says "Fri, 8:00 AM" with no
    "Next", and the teammate's and the always-on sheets end their rows the
    same way. The chat's Scheduled card adds the date: "Next run Fri, Dec
    18, 8:00 AM. Nothing to do until then.". The row opens the task's chat.
  Then Your team, also a section. The trial receipt keeps leading under the
  heading in a trial's last day: while it shows, the sections wait behind
  it (one primary button on the screen) except the old Home's rows, which
  stay in Needs you under it; once it is kept or set aside the sections
  follow. The first visit's starters lead instead when there is no task at
  all, and the quiet day's idea shows only when nothing needs the person,
  nothing is new, in motion or repeating (results already seen may still
  show under Ready for you). Its "Yes, start" and "Another idea" are as
  wide as their words, as on every other card.
  Under the team row, "N tasks finished this week" stays; the always-on link
  goes, since Every week lists them (it stays while the receipt leads, as
  the way into the receipt's list below 580 px).
- **The heading** sums up the page in one sentence
  (`HomeTasks/helpers.ts`, `getHeading`). The title names the most urgent
  part present: "One decision is waiting" ("One thing needs you" when the
  old Home's rows are among them), else "Two results are ready", else "Three
  tasks are in motion", else, with only repeats, "Nothing needs you". The
  line names the rest: "Two results are ready and three tasks are in
  motion.", "Nothing else needs you.", "Three tasks are in motion and
  nothing needs you.", "Nothing needs you yet. It'll show here when
  something does.", "Two tasks run on their own.". Counts are words from one
  to ten, digits after. "You're clear" is said only when nothing needs the
  person, nothing is new and nothing is in motion (the in-motion count falls
  back to the teammates the row says are working, so a working Expert never
  reads as clear). When every waiting card was skipped, the line says where
  they went ("You skipped it for now. It waits at the back."). The first
  visit keeps "Your team is ready" and the receipt keeps its own heading.
- **Status marks** come from one component, `TaskStatusDot`
  (`copilot/components/ChatTasks/components/TaskStatusDot/`), which Home and
  the chat card share and which is the one place a solid hue class appears:
  a warning dot when the person is needed, an info dot for a new result, an
  action dot that pulses (`motion-safe:animate-pulse`) for work going on
  now, and a neutral one; `size-1.5` in a line, `size-2` with a surface ring
  on a face. It is hidden from screen readers; the word or name beside it
  speaks. The team row's face dot uses it: needs you warning, new result
  info, working action and pulsing, so blue always means something to look
  at; the "Needs you" line keeps the warning tone. The full list is
  "Colour and status marks" below.
- **Cards** are surface with `smooth-shadow-ring-sm`, never the lift shadow
  (the card stack and the starter dropped `shadow-lift`).
- **The decision card** (`AskCard`) follows the mock's "A decision". On the
  left, in order: the Expert, the "For" pill with the task's title, the ask
  (h4), then what happens as plain grey lines (`AskLines`, body-md in the
  secondary tone): the why-now sentence ("Nothing runs until you say so.",
  "Waiting since yesterday"), the card's note after it, and, once answers
  have come back, "So far: 9 sent, 1 failed" (`progress`, from the task's
  result; it used to be a "So far" row in the fact table). A single
  approval keeps its own facts in the small table under them. Then the
  buttons, each saying what will happen, at their own width, and "Open in
  chat" and "Skip for now" quiet at the left under them. There is no amber
  pill: the why-now sentence used to sit in a warning-coloured pill with a
  clock (`WhyNowPill`'s "waiting" look, now gone; the calm grey pill stays
  for an idea's and a starter's "Because" and the receipt's end line). On
  the right, the work pane in `surface-muted`: the parts of a group, the
  steps, or the one preview. From 580 px of Home's width it sits beside the
  ask; below that it stacks under the buttons with a hairline above it
  (`CardShell`'s `stackWork`), as the mock's phone view does, where it used
  to be hidden. So a phone shows the parts, and the line that names them
  ("Client 1, Client 2, Client 3 and 7 more") is read out only, on Home at
  any width; an Expert's sheet, which has no work pane, still shows it, and
  shows a question's draft above its choices.
- **The result card** (`ResultCard`) follows the mock's Ready for you, in
  one column with no work pane: the Expert (a 40 px face) with "New" at the
  end of the byline, until it is seen, as the info dot and a grey word
  (`NewMark`, never a pill, and never "Skipped": results are not skipped); the lead as the
  card's h4 in the `h5` style, which is the server's `result_lead` (the
  Expert's conclusion, else its result line, else "I finished “…”.", sent as the
  card's ask); what the answered actions came to as one grey line when any
  were counted ("8 sent, 2 not sent", from the result's counts, so a file
  count never repeats the file rows); up to three points as a plain list
  with grey bullets, named "What I found" for a screen reader, from the
  result's `points` and only those (none given, no list); the files as
  quiet `surface-muted` rows with a secondary "Open" (`FileRow`, shared
  with the chat's task card); then "What I did", a
  ghost button (`aria-expanded`) that opens the task's steps in place in a
  `surface-muted` box (`StepsPane` without a title, since the button names
  them), beside the quiet "Open in chat"; a task with no steps has only the
  link. Last, under a hairline, the one next step as a quiet row
  (`NextStepRow`, shared with the chat's task card and pointer card, in
  `copilot/components/ExpertTaskCard/components/`, as are `FileRow` and
  `ResultPoints`): the Expert's short question, a secondary button that
  says what will happen and a ghost "Not now", in one line from 440 px of
  the card's width and the question on its own line below that. The two
  buttons sit in a group of their own, so when a long button (the server's
  "Yes, every Monday at 8:00 AM") does not fit beside the question they
  wrap under it together, never "Not now" alone on a line. The two stay on
  one line even on a phone: a long button's words wrap inside it and "Not
  now" keeps its width. The row is
  a group named by its question, so each result's "Not now" says which
  offer it turns down. There is no tinted box. Answering it removes the card
  with its confirmation, as before. In an Expert's sheet a result is still
  a row (its lead, and the count line or how many files were saved).
- **The parts of a grouped approval** are one column of rows
  (`GroupedApprovals`, `PartRow`) under a line that says how many and what
  to do: "10 emails. Pick one to read it. Untick any to leave out." ("3
  library folders. Untick any to leave out." when no part has more to
  show). Each row is a bordered surface row with its tick ("Include Client
  3"), the part's title, which wraps and is never cut, one line under it
  (clamped to two lines), and a chevron. The row's button (named by the
  title, `aria-expanded`) opens it in place: its meta line and its text
  show inside the row, under its title, and the row open before closes;
  the first part that has more to show starts open. A part with nothing
  more to show (a part of the task with no summary) has no chevron and does
  not open. What every part shares (the subject of ten emails, the account
  they go from) is in each part's meta line, not in a table on the left.
  The first three rows show, then "Show 7 more", which shows the rest and
  moves focus to the first one it showed. A part left unticked is declined
  when the card is answered, shown or not.
- **One primary button per screen.** The decision in front holds Home's
  only primary button (its first action); its second is secondary. A
  result's next step is a secondary button ("Yes, Mondays at 8:00 AM") with
  a quiet ghost "Not now", on Home and on the chat's task card. In an
  Expert's sheet, "Message Max" is secondary while the sheet lists an ask,
  and primary otherwise. Only the first ask in the sheet has a primary
  button (its first action); a second ask's buttons are both secondary
  (`AskCard`'s `hasPrimary`), and its quiet links are unchanged. A first ask
  with choices has no button, so such a sheet has no primary button, as
  Home has none with that ask in front. The first visit's starter, the quiet
  day's idea and the trial receipt keep their primary button, since no
  decision card shows with them. The old Home's rows under Needs you keep
  the look they have with tasks off except for one thing: the approve tick
  of a workflow approval row and of a held call's row is secondary
  (`FeedAttention` passes `approveVariant="secondary"` to `AttentionRow`
  and `HeldCall`), so a row never adds a second primary button beside the
  decision card, the trial receipt or the first visit's starter. With
  tasks off, the old Needs you passes nothing and its approve tick stays
  primary.
- **A question with choices.** A question card whose chat asked one
  question with choices shows them as buttons, as the prototype's headline
  card does; picking one sends it (above), then the card says "Remy has your
  answer: “…”.", focus moves to the next card (or the heading) and the feed
  is read again soon. A question with several picks or none keeps "Answer
  in the chat". What the Expert wrote when it asked shows as "What Remy
  wrote" (markdown, as in the chat): in the work pane (beside the card, or
  under it on a narrow Home), and above the choices in the Expert's sheet,
  where there is no work pane. The pressed choice shows it is sending;
  when the pick does not land, focus goes back to it. A pick the chat could
  not start a turn for says why as "Try that step again" does (no plan, the
  usage limit, or too many tasks running at once in the server's words). Long choices wrap
  inside their buttons. An answer given offline says "You're offline. Your
  answer goes when you're back online." in a live region that is always
  there, so it is read out.
- **Try that step again** on a stuck card uses the same continue helper as
  the chat's card, and one reading of the continue route's errors
  (`copilot/continueFailure.ts`, shared with the paused card's Keep going):
  too many chats running says so in the server's words, not as a usage
  limit. In the chat it runs on the composer's model, is busy while it
  asks (a second press asks nothing), and is offered only where the chat
  can follow the turn it starts (not in the side panels: the team page's
  drawer, the builder's and memory's chats).
- **Grouped approvals** say, once answered, that the actions were approved,
  not done, in the words the server's answered line uses ("3 approved. Max
  is on it.", "None approved. Max is carrying on without them."): the
  Expert's next turn runs them, and the result card later counts what came
  of them in each action's own past verb. Home reads the feed 400 ms after
  an answer, then every 5 seconds while the feed says a task carries an
  answer (`summary.carrying_on`), until the Expert's reply lands. Until the
  first read after the answer lands, the answering Expert shows in the team
  row as working with the answer's line, never Ready, and the task shows
  under In motion with that line, so the heading counts it in motion. A card
  that then leaves the feed for a task the person answered on this page this
  visit leaves quietly: no "Answered elsewhere", not counted in the "N done"
  chip. Other asks that leave the feed still say "Answered elsewhere" (as
  the toast when the card was in front, and a done tick in the stepper);
  such a card is never on screen again as a live ask.
- **Loading and failing.** While the feed loads, Home shows the cards'
  shape in a status region that says "Loading your tasks" to a screen
  reader. When it cannot be read, Home says "Couldn't load your tasks."
  with one "Try again", in an alert, the same form as the chat's card
  (`ExpertTaskCardError`); the shared `ErrorCard` and its report buttons
  are not used here.
- **No cached first paint.** Home draws only a feed read during this visit
  (`useHomeTasksFeed`). The feed's query is dropped when Home closes
  (`gcTime: 0`) and read again on every visit (`refetchOnMount: "always"`),
  and a feed the cache already holds (from a remount, or a future prefetch)
  is not drawn until this visit's own read lands: until then Home shows the
  loading shape, and if that read fails, "Couldn't load your tasks." rather
  than the older cards. Nothing from an older feed is marked seen, counted
  as answered elsewhere or reported shown, and `home_viewed` waits for the
  read too. Once it has landed, refreshes (focus, the poll, after an answer)
  keep the cards on screen, so ticks and the card in front are not lost. A
  tab hidden for long is drawn from its last read until the focus read
  lands; swapping it for the loading shape would lose the queue's state.
- **The card in front.** Needs you shows one decision at a time and keeps
  the one the person is on: a feed read that ranks another ask first never
  swaps it under them (`useFrontCard`); the new ask waits as a step, so
  their ticks are never lost. Results are never in front and never steps:
  they all sit under Ready for you, so an ask that arrives while a result is
  open shows under Needs you at once, the heading counts it, and focus
  stays where it was. With nothing in front (the first read, or once the
  one in front was answered), the first open decision comes to the front.
  The stepper's "N done" counts asks only. Results are not skipped, so
  "Skip for now" is on decisions only.
- **A result seen once stays seen.** Home marks a result seen once it is
  on screen under Ready for you (the first time 30% of its card is in view,
  through the chat card's `useSeenWhenShown`; once per card; with no
  IntersectionObserver it counts as shown when drawn), and when it is opened
  from Home: "Open in chat" on the card, its row under "New" in a
  teammate's sheet, or its file. A result seen before is not reported shown
  or marked again. A seen result stays under Ready for you for the day it
  finished in, after the new ones, without "New", and counts as new nowhere
  (the heading, the section's count, the team row, the teammate's "New").
  A result seen here stays on screen for the visit even when a read drops
  it. A result that leaves the feed (its day is over) leaves quietly: it
  is not counted in the "N done" chip and not said to be "Answered
  elsewhere", which is for asks.
- **While someone works** In motion lists the work and no idea is offered,
  though the feed may carry one. Home reads the feed every 15 seconds while
  someone works, every 5 while a task carries an answer in flight, and every
  minute otherwise, and again whenever its tab comes back into view. A
  step's tick is saved as the reply streams it (the start during the
  reply), so In motion's count and the team row's line agree with the chat
  card's by the next read.
- **The team row** shows a working teammate's `line` in place of "Working"
  ("3 approved. Max is on it." while a task of theirs carries an answer),
  on up to two lines; without one it says "Working". A cell truncates a long
  name, which its spoken name and the sheet's heading give whole. Their
  sheet shows their asks, then "New", "Working now" (each task they work
  on, by its title, then what it is doing, from `working_tasks`), "Always
  on" and "Finished this week" (this week's only, as its count), each row
  opening its chat at the task, and says they are free only when every list
  is empty.
- **Hire an Expert.** While the team has room, the team row's last cell
  reads "Hire an Expert" with "Opens the hiring list" and links to the
  Marketplace's Experts list (`MARKETPLACE_EXPERTS_HREF`, where the Team
  page's own "Hire expert" goes), not to the Team page, which shows the same
  Experts again.
- **Every decision card says what it is for.** An approvals card (one part
  or a group), a question (with choices or without), a sign-in and a stuck
  card, on Home and in an Expert's sheet, show a calm grey pill under the
  byline and above the ask: "For" in the secondary tone and the task's
  title in primary weight (`HomeTasks/components/ForPill`). Its title
  describes the card's buttons (`aria-describedby`), so "Connect it in the
  chat" is read with the task it acts on. The fact table no longer has a
  "For" row. A result card has none: its own words name what was done.
- **Headings and keys.** Home's heading is an h2, each section's title an
  h3 ("Your team" included), a card's question an h4 and a pane's title in
  the card ("What Maria did", "The email") an h5; each keeps its look. In an
  Expert's sheet a card's question is an h3 under the sheet's title, and the
  first visit's starter and the quiet day's idea, which sit under the page
  heading, are h3 with their pane titles h4. The list of every card, behind
  "+N" or the phone's dots, holds the decisions only, is titled as people
  say it ("3 need you") and moves with the up and down arrows, Home and End,
  as the steps do with left and right; Tab still goes round it.
- **Steps beside a card** use the chat's words (`StepRow`), held still
  since Home never shows a turn running: a tick for "Done", an empty circle
  for "To do", a still dark dot for "In progress" (the working dot,
  `TaskStatusDot`, without its pulse; never brand) and an alert for
  "Failed". On a card that waits on the person (an OK, a question, a
  sign-in) the step in progress is the warning dot (`TaskStatusDot`, needs
  you, in a line) and is read "Waiting on you"; it used to be a clock in
  the warning tone. A stuck card keeps its failed step, and a result's
  finished task keeps "In progress".
- **The first visit** (no task at all, and ideas to offer) keeps "Your
  team is ready" and leads with one starter card the width of Home
  (`StarterCard`, a `CardShell` with no width cap). On the left: the Expert;
  why it is offered in the calm grey pill (`LabelPill`), with "Because" as a
  small grey word before a clause that reads after it (the plan's "Because
  listings eat your evenings." loses its own "Because" and full stop, a bare
  lower-case clause keeps its words), while a reason that is a sentence of
  its own ("Most founders start here.", as the role sets write them) stands
  alone in the pill; the ask as stored (an h3, never prefixed "Want me
  to"); a line under it on what happens only when the view has one (no
  stored idea carries one yet, so the feed sets none); then "Yes, start",
  the screen's one primary button, and a secondary "Show me another" when
  there is more than one starter, which moves the lead to the next starter
  (back to the first past the last) and puts focus on its ask. On the right,
  in the card's `surface-muted` work pane, "What you'll get after the first
  run." (an h4) and the plan's stored lines (`gets`, see Starter tasks) as
  label and description rows in a raised box (`FactTable`'s `raised`
  variant: surface with a hairline); below 580 px of Home's width the pane
  stacks under the buttons. An idea stored before, or one whose wording call
  failed, has no lines: then there is no right side and the left fills the
  card. Nothing is a sample: the lines say what will be there, never a value
  (policy F), and the mock's box title ("Monday digest") is left out, since
  no stored line carries one. The other starters are rows under "Or start
  with" in one card the width of Home (`TaskRowList`), each opening into the
  starter card. The starter's view no longer has steps or a time: suggested
  tasks carry neither, so the "What Max will do" pane and the "Start here"
  tag are gone.

## Colour and status marks

Part 5 of the second pass keeps Home, its sheets and the chat's task card
close to monochrome. Neutrals carry the page (canvas, surface,
`surface-muted`, `surface-hover`, the foreground roles, separator and
`border-base`); cards are surface with `smooth-shadow-ring-sm` and a card's
work pane is `surface-muted`. There is one primary button per screen, on
the decision that needs the person. Brand purple is for upgrade and
promotion only, so none of it shows here, and there is no accent or tinted
panel. A hue shows only as a small mark beside words, never as a fill
behind them.

**The check.** `home/__tests__/tasks-colour-roles.test.ts` reads every
`.ts` and `.tsx` under `home/components/HomeTasks`,
`home/components/HomeTasksFeed`, `copilot/components/ChatTasks` and
`copilot/components/ExpertTaskCard` (the chat's task card), leaving out
tests, stories and fixtures, and fails, naming the file and line, on: a
brand or accent class (`bg-`, `text-`, `border-`, `ring-`, `outline-`,
`fill-`, `stroke-`, `from-`, `via-`, `to-`, `shadow-` and the like, with
any prefix or opacity); a brand or accent tone (`tone="brand"`,
`iconTone: "brand"`, `"accent"`); a tinted surface (`info-`, `warning-`,
`success-` or `error-surface`); a solid status fill (`bg-warning`,
`bg-info`, `bg-success`, `bg-error`) anywhere but `TaskStatusDot.tsx`; and
an import of `Badge` or `RunStatusBadge` (no filled status pills). One line
is allowed by name: `StepChip`'s done tick on `bg-success-surface`.
Comments may name a class they do not use. The scanner
(`home/__tests__/colourRoles.ts`) is tested on hand-written strings too.
Run on the tree before G15 it lists the old amber why-now pill, the stage
track's and the live line's blue and amber fills, the team row's blue and
amber dots outside `TaskStatusDot`, the scheduled notice's blue panel, the
stuck notice's red panel, the brand step marks on Home and in the chat and
the jump mark's brand outline.

**The inventory**, checked by `home/__tests__/tasks-status-marks.test.tsx`,
which renders Home, a teammate's sheet and the chat's card in each status:

| Status | Mark | Where |
| --- | --- | --- |
| Needs you | The warning dot: `size-1.5` in a line, `size-2` with a surface ring on a face | Team row face; the chat card's status mark and live line; a decision card's step held by the person ("Waiting on you"); an answer that can't be confirmed |
| Needs you, in words | The warning tone on the team line's "Needs you" | Team row |
| A new result | The info dot (`size-1.5` in a line, `size-2` on a face) and "New" in the secondary tone | A result card's byline; team row face ("New result" in the secondary tone) |
| Working | The action dot, pulsing (`motion-safe:animate-pulse`) only while a turn works on it | The chat card's status mark, live line and step in progress (still between turns); team row face (pulsing); Home's step in progress (always still: Home shows no turn running) |
| Done | The success tick | `StepChip`'s done chip (on `success-surface`, behind no words); the chat card's status mark and done steps; Home's done steps |
| Scheduled, Stuck, Stopped | A light grey dot (`fill-subtle`) and a grey word | The chat card's status mark |
| Error | The error tone on the words that say what went wrong (a stuck task's reason, an answer that did not land), and on the small alert icon beside a failed step or a card that could not load; never a fill, a panel or an error surface | The chat card; Home's decision cards and steps |
| Skipped | A grey tag (`CardTag`: `surface-hover`, secondary text) | The list of every card on Home |

No element that holds words has a status hue behind it, no element has a
brand or accent class, and the pale green sits only behind the stepper's
tick, on Home, a teammate's sheet and every status of the chat's card.
Status is never a filled pill: it is a dot and a grey word, the StatusBadge
pattern. The grey pills that are left name things, not statuses ("For"
and the task's title, "Because" and a reason, the receipt's end line).

## Otto's email

`NotificationType.TASK_UPDATE` (templates `task_update.*`, product stream) is
one email from Otto when tasks need the person or have a result, never for
progress: it reads only tasks that are Needs you or Done, so a task that
turns Stuck is not emailed, and Home and the chat show it. It follows the
Alerts switch and the unsubscribe link, as the Alert does, and it shares the
daily limit on product email with its siblings: an email the limit drops is
not sent later, and its tasks stay on Home.

- **When.** The scheduler job `send_due_task_updates` runs every
  `TASK_EMAIL_CHECK_INTERVAL_SECS` (5 minutes). While neither `expert-tasks`
  nor `expert-tasks-test` may exist in PostHog (with no PostHog key, as on a
  self-hosted or local stack, neither can) and `FORCE_FLAG_EXPERT_TASKS` is
  not set, it returns without a query. Otherwise it hands each due account
  to the notification work queue (`PassWorkKind.TASK_UPDATE`).
- **What a task holds.** A task that needs the person holds a set of items:
  - each approval card linked to it that still waits, known by its review
    row (a review id comes back for each new park, its row is new each
    time), read as Home reads it: a link waits and its review is `WAITING`
    for the same call. A card that names no call (an MCP tool's) is
    returned again while it waits each time the same call is proposed, and
    each proposal is linked on its own: it is still one item, one action
    for level 1 and one part of one card on Home, held by its first link
    made since it was parked (`expert_task_cards.card_links`), the rule the
    email dates it by. Its answer names no call either, so it answers each
    of the task's links of that review still waiting whose call was
    proposed before the answer in the chat (each link records its call's
    place in the chat); a link proposed after holds the card parked again,
    however the keeper's runs fall. Only a task with such a link counts
    the answer: an older task's link of the same review, answered before,
    is an earlier park's (`expert_task_links.answers_link`). While it
    waits it stays with the task that linked it first: the same call
    proposed again once a newer task is open in the chat is not linked to
    that one too (`link_task`);
  - the chat's open question, whether or not a card comes before it in the
    waiting line, known by its words (case and spacing aside) and the time
    of the person's last own message in the chat before it was asked. A
    message the person typed counts; an answer the platform wrote for them,
    a subtask's follow-up, a hidden row, a kickoff or a message another
    session sent does not. So the same question asked again before they
    wrote (by a schedule, a subtask, another session, or a card's answer
    waking the chat) is the same item, and the same question asked after
    they wrote is a new one. A credential request is a question too;
  - a sign-in, a pause or a result it cannot confirm, known the same way:
    by its words and the time of the person's last own message before it.
    So a sign-in asked again before they wrote is the same item, even after
    a turn that asked for nothing or a card that came first for a while.

  Level 1 names the question or the ask in words in each `needs_you` entry
  (`item`, read by `backend/data/expert_task_asks.py`), and logs an entry
  when the task starts needing the person, when its words change, and when
  it waits on a new item in the same words. The email reads that item from
  the task's latest entry, and a question only while the chat still asks
  it: a question the record has not caught up with yet (its turn still
  runs, its keeping failed, or tasks were off when it was asked) waits for
  the next run, so no email tells it in the words of what came before.

  A task that finished with a result not seen on Home since holds one item:
  its finish entry. Each item is dated from when it first appeared: a card
  when it was linked, the question or the ask in words at the first entry
  that named it, so asking it again does not restart the email's clock. The
  query is in `backend/data/expert_task_email_sql.py`.
- **Which tasks.** Every `email_sent` event records the items it told for
  that task. A task is due when it holds an item that no `email_sent` of it
  recorded, that first appeared after its latest Home skip (a skip counts as
  told for what was there when the person skipped, also when it is asked
  again later) and within `TASK_EMAIL_LOOKBACK_HOURS` (48), in a chat that
  is not archived. So a new card is told even while an older one waits, and
  a new question even when a card comes first or was answered since; a card
  answered, an ask made again before the person wrote, a seen mark or new
  words with nothing new behind them tell nothing.
- **Per account.** An account is due once the newest untold item of each of
  its due tasks is `TASK_EMAIL_QUIET_SECS` (10 minutes) old, or the oldest of
  them has waited `TASK_EMAIL_MAX_WAIT_SECS` (30 minutes) past that; every
  due task of the account then goes in one email. Nothing is sent while tasks
  are off for the account, or while the person wrote in one of their chats
  within `TASK_EMAIL_ACTIVE_SECS` (10 minutes).
- **Whether the email can reach the person.** The chat's card promises an
  email only when the server says one can reach the person:
  `GET /api/tasks/chat/{session_id}` answers `email_reachable`
  (`backend/data/task_email_reach.py::task_email_reachable`), read again
  with each read of the chat's task list. The notification service drops a
  task email when `enable_user_notifications` is off, the account has no
  address or its address is not proven or has bounced, the Alerts switch is
  off, the account is outside the product mail audience
  (`data/product_mail_audience.py`), its daily limit is zero or used up, or
  the address is a preview one, and it sends no email at all when Postmark
  is not configured. The answer is true only when every one of these that
  can be known before an email exists passes now, and it asks the sender's
  own functions for them (`sends_email`, `wants_notification`,
  `is_product_mail_recipient`, the address proof, `is_preview_address`), so
  no rule is written twice. With `enable_user_notifications` off, or no
  Postmark, it reads nothing; otherwise it reads the account once, with its
  trial, and the cached proof of the address last, only for an account that
  passed the rest. It never fails the request: an error is logged and
  answers false, so the card never promises an email that may not come. A
  true answer is not a guarantee: the day's limit can be used up by the
  time the email is due, the email waits while the person writes in a chat,
  and a task that turns Stuck is not emailed; it waits on Home and in the
  chat.
- **The REST server answers from its own settings.** Before tasks, only the
  notification service (and the Briefing pass, through the database
  manager) read `ENABLE_USER_NOTIFICATIONS`, `USER_NOTIFICATIONS_AUDIENCE`
  and `USER_NOTIFICATIONS_ALLOWLIST`; `email_reachable` reads them in the
  REST server. So the REST server needs the same three values as the
  notification service, or the card's answer drifts from what is sent. The
  allowlist is the case to watch: set only on the notification service for
  a canary, the REST server falls back to the audience and promises an
  email to every paying account while only the listed inboxes get one.
  Outside hosted production the REST server also reads the Postmark token
  (`POSTMARK_SERVER_API_TOKEN`); hosted production never starts the
  notification service without one, so there the answer does not read it.
  docker-compose gives every backend service the same env file, so local
  stacks agree; check the hosted environment's settings before the flag
  goes on.
- **Once.** Before the email is queued the account's tasks are locked and
  read again, and an `email_sent` event, with every item the task holds, is
  written only for a task whose state (its status, its words or result, and
  its items, fingerprinted in the query) is still the one the worker read,
  and still due; the email is built from what that read returns. Two
  workers never both record one state, and a worker that read a state the
  task has since left records nothing. A failed publish loses that email
  rather than risk a second one.
- **What it says.** Tasks that need the person first, then results, oldest
  first within each; at most `TASK_EMAIL_MAX_TASKS` (5) are listed and the rest
  counted. What a task waits on is in the words of its record, but for a
  sign-in, whose words ("You to connect GitHub") read on from Home's
  "Waiting on": the email says them after a colon ("What Max needs from
  you:", "Waiting on:"), so it names the thing, "A connected GitHub
  account" ("A connected account" when no app is named). A sign-in closed
  in the same turn it was asked is never told. It
  names every item the email records: words counting approval cards count
  only the cards that still wait (none, no words), and one card that still waits is
  named by its headline, as Home and the chat ask it ("Your OK to create a
  library folder “Client notes”"); the words of a question or another ask
  are followed by the cards waiting behind it ("Your answer and your OK to
  create a library folder “Client notes”", "Your answer and your OK on 2
  actions"); and once an earlier email told the task, the cards no email
  told are named as new ("Your OK on 3 actions (1 new)", "Your OK on 2 new
  actions", or "(new)" after one card's headline), so an email about
  something new never repeats an earlier one word for word. A result's
  plain line ("Finished: report.md") is left out, since the files line
  names the files; a next step the Expert offered that the person has not
  answered is named after the result, in Otto's voice, with where to say yes
  ("Max offers a next step: LinkedIn post every Monday. Say yes on Home or
  in the chat."), its first letter cased as Home's asks are
  (`words.lower_first`, which keeps a first word such as "LinkedIn"). A
  quoted title's own closing full stop goes outside the quote, as on Home
  (the template's `bare`); a quoted title or a next step that ends in "?",
  "!" or the "…" of a trimmed one gets no full stop after it, and a next
  step that ends in "." gets no second one (the template's `stop`).
  With one task the button opens its chat at its card; with several, each
  task links to its card and the button opens Home.
- **The link.** `/copilot?sessionId=<chat>&task=<task id>&from=task_email&email=<email id>&link=<button or task>#task-<task id>`
  (`backend/copilot/tasks/card_link.py`). The chat's task card uses
  `task-<task id>` as its element id. Each email has its own id
  (`TaskUpdateData.email_id`), made by `send_task_update` before the email
  is recorded and kept on each task's `email_sent` record, so an open can be
  checked against the person the email went to; the button of an email about several tasks
  opens Home with the same marks and no task (`home_url`). The task id is in
  the query as well as the hash because signing in loses the hash: the page
  puts the hash back, records the open (see Measuring it) and drops the
  marks, with tasks on only.
- **Chat approvals.** With tasks on, the chat's awaiting-review alert leaves
  out the approvals of a task that needs the person (`find_task_by_link`,
  status NEEDS_YOU), since this email tells those and only those. A card
  that names no call is found through any of its links, the one Home and
  the email take. Linking
  a card marks its task changed (`link_task` moves `updatedAt`), so the
  email reads a new card of a task that has needed the person for longer
  than its lookback, even when the keeper's write after the link is lost. A
  card a task holds without asking for it (the keeper's write after the link was
  lost, or a scheduler read failed) is held back while that task has not
  read past the card's row, within the same hour as below, and then told by
  the alert. The keeper links an approval after the alert was raised, so the
  alert engine and the Briefing re-derive each chat alert among their
  conditions first
  (`review_alerts.sync_chat_review_alert`, which resolves the alert or
  refreshes its count and never raises it anew). While one of a chat's
  approvals is a card parked within `KEEPER_LINK_HOLD` (an hour) that no task
  has yet, its alert is held back, neither told nor resolved, because the
  keeper gives the card to a task when the turn that parked it ends; a card no
  task takes within the hour is told by the alert. A card the gate parked
  naming no call is held the same way, its row found by its review id
  (`review_alert_hold.py`); an approval the gate did not park is told after
  the usual debounce. No hold where the keeper
  gives the card to no task: in an archived chat, in a subtask thread
  (`run_sub_session`) with no task of its own (the chat that started it keeps
  the task), or in a row the keeper has already read past
  (`chat_task_watermark`). Those cards are told after the usual debounce, as
  with tasks off. A teammate's thread (a delegation) gives its cards to its
  task like any Expert chat, so its alert is held the same way
  (`review_alert_hold._keeper_gives_cards_to_tasks` reads
  `works_for_another_chat`, which names subtask threads only). A held alert keeps the account due on every pass of the
  alert engine, so the rest of the account's conditions go out only once one
  of them has sat out the debounce itself, and still go out together. Once
  a run has given the cards it parked to a task, the keeper calls the same
  function through the DatabaseManager (`approvals.settle_review_alert`, one
  attempt, a failure only logged), so the alert resolves at once instead of
  at the alert engine's next pass and the account stops being due on every
  pass. It calls it as well after any run while a card waits, because the
  run may have moved the task that holds a card to need the person; an alert
  already sent, which the engine no longer re-derives, would otherwise go on
  counting that card. A run with no card parked or waiting leaves the alert
  alone. Both tellers
  re-derive the alert before telling it anyway, so this call changes when
  the alert is settled, never what is emailed. With tasks off the alert is as
  it was.
- **Phone push for chat approvals.** The push to the person's phone
  (`push.triggers.push_review_waiting`, from `sync_awaiting_review`) follows
  the same count: it rings when the count of approvals no task that needs
  the person holds has grown since the alert's stored count, once for the
  newest of them, with that count as the badge. A card a task already asks
  for does not ring. The hour's hold above keeps back only the alert's
  email, not the push, so with tasks on a new card rings the phone as soon
  as it is parked; once the keeper gives it to a task that needs the
  person, Otto's task email tells it as well. The sync reads the stored
  count before it reads the queue and the tasks, so a re-derive of the
  alert that lands while it reads them (it rewrites the count) cannot make a
  new card look old; only one landing between the card's save and that
  first read still can. With tasks off the push is as it was.
- **Previews.** `task-update-needs-you`, `task-update-ready-with-file` and
  `task-update-three-at-once` in `backend/notifications/design_system_fixtures.py`.
- **Analytics.** `task_update_runner.on_task_email_sent` runs in the consumer
  once a task email has really been sent and sends `expert_task_email_sent`
  for each task it told about (`TaskUpdateData.told`: ids, owner, origin and
  kind only). See Measuring it.
- **Not yet.** A question or a credential request from a subtask thread
  (`run_sub_session`; it works for the chat that started it and has no task
  of its own) belongs to no task, so no email tells it, and Home's question
  rows leave delegated threads out (`copilot/db.py`, the sessions with a
  pending question). A teammate's thread's questions and approvals belong to
  its task, so they reach Home as task cards and this email tells them.
  Nothing wakes the chat that delegated when the work lands after its turn;
  the pointer there shows the result, and Otto says who has the work.

## Measuring it

PostHog events for tasks (SECRT-3924). The full list with every property is
the Tasks section of `docs/engineering/tracking-plan.md`; names are in
`backend/util/posthog_events.py` and `frontend/src/services/analytics/posthog-events.ts`.

- **Who.** Only accounts with tasks on send them. Every sender asks
  `analytics_group(user_id)` (which reads `tasks_group`) first and sends
  nothing without a group; with no PostHog key it asks nothing and reads
  nothing. Each event names the group
  (`tasks_group`: `on` for the test arm, `flag` for the flag), and the test
  arm's events add `$feature/expert-tasks-test: on` so PostHog experiments
  can read them. Home's card events take the group from the feed
  (`HomeFeed.tasks_group`).
- **What.** Ids, fixed words, counts, seconds and booleans. Never a title, an
  ask, a step, a result, a file name, a prompt, an Expert's name or an email
  address. A word read back from the task's log is sent only when it is one
  of the known words, else `other`
  (`backend/copilot/tasks/analytics_privacy_db_test.py` drives every event
  with marked text and checks none of it comes out).
- **From the task's log.** `expert_task_created`,
  `expert_task_waiting_started`, `expert_task_answered` for a question,
  `expert_task_finished`, `expert_task_stuck`, `expert_task_cancelled` and
  the next step offered or accepted are sent by
  `backend/data/expert_task_analytics.py` right after the write that logged
  them commits, whoever wrote it (the keeper, the tasks API, the next-step
  tool, an Expert's reset). A write that lost the version check, was rolled
  back or found the task already there logs nothing, so it sends nothing.
  Each is keyed by task, version and kind, so a retry is the same event.
  Level 1 logs `needs_you` whenever the waiting words change, because the
  email reads them, but marks whether the entry asks anything new
  (`new_ask`): one of two cards answered changes "Your OK on 2 actions" to
  "Your OK on 1 action" and starts no wait; a card added while the task
  waits does, and so does a sign-in, a pause or a result to check asked
  again after the person wrote in the chat (writing cleared the results
  before it, so every result to check then is new, however many). The
  person writing does not ask cards still waiting again.
- **Answers.** An approval answer is sent by the review service once it is
  stored (`backend/copilot/tasks/answer_analytics.py`), with where it was
  given: Home sends `surface: home`; the chat sends `chat`, or `email` when
  that chat was opened from the task email in the same tab (the page keeps
  this in session storage); the API and chat bots read `other`. One event
  per task per request, counting only the cards that request answered: a
  card another surface had already answered the same way (a stale tab, a
  retry, two answers at once) was counted there, so the event never counts
  it twice or credits it to the wrong place
  (`process_all_reviews_for_execution` reports those cards in
  `answered_elsewhere`). A card that names no call (an MCP tool's, linked
  under the chat's call id) counts for the task Home and the email show it
  on: the one whose link, still waiting, was made first since the card was
  parked (the review service passes when each card was parked;
  `expert_task_links.approval_where` and `card_holder`), so a task that held
  an earlier park of the same review id is not counted too. A question
  counts as answered when the person writes back in its chat, or picks a
  choice on Home (level 1 logs either, once). A pick on Home reaches the
  chat as the person's message, marked as given on Home
  (`backend/copilot/tasks/signals.py::HOME_ANSWER_KEY`, set by
  `POST /api/tasks/{id}/answer`), so level 1 logs it with `surface: home`
  and does not count it again as written in the chat. A next step taken up
  says where too.
- **The email.** `expert_task_email_sent` once the email has really gone,
  one per task it told, keyed by the email's id and dated when it was
  queued, so a redelivery is the same event even after midnight. The email's
  id is made before it is recorded, kept on each task's `email_sent` record
  and carried by its links. `expert_task_email_opened` when the app is
  opened from one of its links: the page posts `POST /api/tasks/email-opened`
  once (404 while tasks are off; 204 always otherwise, since it is only
  analytics). It counts only when the email id is on one of the person's
  `email_sent` records (and the named task's), so a forwarded email or a
  made-up id sends nothing. Keyed by email and task at the open's own time:
  the same link opened again the same day counts once, and a later day's
  open is a new one.
- **Properties.** Every event names the group. Events about one task carry
  its id, owner, origin, status and chat; `expert_task_email_sent` has no
  status or chat, and the email's Home button open (`opened: home`) carries
  only the group, `email_id`, `link` and `opened`.
- **Home.** `home_task_card_shown` (once per card a visit) and
  `home_task_card_skipped`, from the browser. Home only renders with tasks
  on, and like the server's senders the page sends nothing when the feed
  names no group (`HomeFeed.tasks_group` is null when the group read failed
  or the flag went off within the switch's minute). A decision is shown
  when it comes to the front of Needs you, a result the first time 30% of
  its card is on screen under Ready for you. A card's `position` and
  `cards_total` come from the card queue itself (`HomeTasksContent` passes
  the shown card's place to `onCardShown`, `useCardQueue` a skipped card's
  to `onSkip`): its place among the cards
  still open, skipped ones at the back, however an earlier card was
  answered. Answering a card is the server's `expert_task_answered` with
  `surface: home`, not a browser event.
- **Limits.** Every sender goes through one gate,
  `backend/util/task_analytics.py::analytics_group`: no PostHog key reads
  nothing, and the group read is cut off after a second. A sender's own
  reads after it (the answered cards' tasks, the opened email's record and
  task) are cut off after another second, and an answer with no task card
  in it (a graph's own review) reads nothing at all. A send never raises:
  analytics never holds a turn, fails a write or a request, or makes the
  email consumer send twice.

