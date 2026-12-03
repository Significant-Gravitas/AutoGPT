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
