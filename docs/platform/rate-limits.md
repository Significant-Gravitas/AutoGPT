---
description: Every AutoGPT Platform rate limit, from chat allowances to workflow runs, sign-ins and API calls, with when each resets and any self-hosted setting for it.
layout:
  description:
    visible: false
---

# Rate Limits

## Overview

The AutoGPT Platform limits how much any one caller can do in a given time, to control cost and prevent abuse. This page lists those limits: what each one covers, what it counts, how big it is, when it resets, and what you see when you reach it. If you self-host, it also names the setting that changes each one.

A limit is counted per **account** (everything you do while signed in, on any device), per **IP address**, or once for **everyone together**. [Client IP Addresses](client-ip.md) explains how the Platform determines the IP address it counts by.

{% hint style="info" %}
The numbers on this page are the Platform's built-in defaults. On AutoGPT Cloud, your plan sets the size of your chat allowance: see the [pricing page](https://agpt.co/pricing), and the **Usage limits** popover in the chat for your own figures.
{% endhint %}

### When you reach a limit

Most limits refuse the request with `429 Too Many Requests` and a message saying which limit you reached. Where the response carries a `Retry-After` header, it gives the number of seconds until you can try again. Some limits don't refuse anything: the work waits in a queue, or you get a simpler result. Each section below says which.

## Chat with Otto and your Experts

### Daily and weekly chat allowance

Every message you send to Otto or an Expert uses part of your chat allowance, measured by what the AI models cost to answer it. The allowance has two windows, and a message is refused when either is used up:

| Window | Resets                    | Default (self-hosted) |
| ------ | ------------------------- | --------------------- |
| Daily  | Every day at 00:00 UTC    | $2.50                 |
| Weekly | Every Monday at 00:00 UTC | $5.00                 |

- **Counted per:** account.
- **On AutoGPT Cloud**, each plan has its own allowance, which can change without a new release. The **Usage limits** popover in the chat shows how much of each window you have used and when it resets.
- **Free trial:** a trial has one allowance for the whole trial instead, to use at any pace. It doesn't reset, and it can't be reset with credits.
- **What counts:** chat messages, tasks you continue, replies read aloud in voice mode, messages to Otto from chat apps you've linked, such as Telegram or Discord, and starting a computer's desktop from a chat or an Expert's page, which counts the running time it gives the computer, at about $0.08 an hour. Messages answered through your own connected ChatGPT or Microsoft 365 Copilot account don't count.
- **What you see:** the chat says you've reached your daily or weekly usage limit and when it resets, and your message isn't sent. You can have a paused task resume, or a message send, when the allowance comes back. The API answers `429`, with the window and its reset time in the response body. Starting a computer's desktop is refused with `429` and the same message.
- **Reset with credits:** when the daily window is used up and the weekly one isn't, you can spend $5.00 of credits to reset the daily window, up to 5 times per UTC day. A sixth attempt is refused with `429`.

**Self-hosting:** set `CHAT_DAILY_COST_LIMIT_MICRODOLLARS` and `CHAT_WEEKLY_COST_LIMIT_MICRODOLLARS` on the backend, in microdollars (1 USD = `1000000`). The defaults are `2500000` and `5000000`. A negative value such as `-1` removes that window's limit, and `0` allows nothing. The [single-container image](single-container.md#autopilot-spend-caps) sets both to `-1`. Resets with credits need the credit system on (`ENABLE_CREDIT=true`). `CHAT_RATE_LIMIT_RESET_COST` sets the price of a reset in cents (`500`; `0` turns resets off), and `CHAT_MAX_DAILY_RESETS` the number per UTC day (`5`; `0` means no limit). `CHAT_E2B_DESKTOP_USD_PER_HOUR` sets what a desktop's running time counts at (`0.08`; `0` counts none).

### Tasks running at once

| Limit                    | Default | Counted per | Setting                               |
| ------------------------ | ------- | ----------- | ------------------------------------- |
| Tasks running at once    | 5       | account     | `MAX_RUNNING_COPILOT_TURNS_PER_USER`  |
| Tasks running or waiting | 15      | account     | `MAX_INFLIGHT_COPILOT_TURNS_PER_USER` |

A task is one reply that Otto or an Expert is working on, in any chat. When 5 are running, a new message waits in a queue and starts by itself when one finishes; the chat says it has been queued. When 15 are running or waiting, a new message is refused with `429`, and the chat asks you to wait for one of your tasks to finish. Subtasks that Otto or an Expert starts count too, but they never take your last free running slot.

### Messages sent while Otto is working

While a reply is in progress you can keep sending follow-up messages, which Otto reads as it works.

- **Up to 30 a minute** per account, across all your chats. The minute starts with your first follow-up. Past that, the follow-up is still delivered, but the response is `429` so the app slows down.
- **Up to 10 waiting** per chat. A newer follow-up pushes out the oldest one still waiting.

Neither is configurable.

### Workflows Otto runs for you

In one chat, Otto can run each workflow up to 30 times and set up to 30 schedules for it. Past that, Otto tells you it has reached the maximum for this chat. Self-hosters can change both with `CHAT_MAX_AGENT_RUNS` and `CHAT_MAX_AGENT_SCHEDULES` (default `30` each).

### Actions outside the Platform in Auto

In a chat set to **Auto**, an automatic check can decide which of Otto's actions outside the Platform run at once: an email, a payment, a post, something typed into a website. Where that check is on, Otto counts what has run since your last message, and asks you before it goes on:

| What Otto did                                                | Asks you after |
| ------------------------------------------------------------ | -------------- |
| Something hard to undo, such as an email or a payment        | 10             |
| Any other use of a service or a website outside the Platform | 50             |

- **Counted per:** chat, each kind by itself. One run of a workflow counts once, whatever its steps do. A single click or look on a website isn't counted, unless something was typed there earlier in the chat or the click is hard to undo.
- **What you see:** an approval card for the next action. Nothing is refused for good.
- **Resets:** with your next message, or when you approve that card. Declining it doesn't start the count over.

Not configurable.

## Experts

### Number of Experts

| Counts                                                | You | A team in a company organization |
| ----------------------------------------------------- | --- | -------------------------------- |
| Experts at work, so not archived                      | 20  | 50                               |
| Experts made from scratch, archived ones included     | 100 | 500                              |

Another one is refused with `409 Conflict`. Archiving an Expert makes room for one at work, not for one more that you make yourself; hiring from the marketplace doesn't count towards that. Not configurable.

### Weekly budget per Expert

Each Expert you hire has a weekly budget for the work it runs on its own: its schedules, its triggers, and the workflows it runs for you. The default is $5.00 a week per Expert, and you can change it for each Expert or turn it off. The week starts on Monday at 00:00 UTC.

- At 80% of the budget, the Expert posts a warning in its chat.
- At the budget, the Expert pauses its schedules and says so in its chat. Its scheduled and triggered runs are skipped, and starting one of its runs by hand is refused with `409 Conflict`. The pause doesn't lift when the week ends: resume the Expert's schedules to continue, which also starts its counts over, for the week and for its daily and 5-hour limits (below).
- The Expert's page shows what the week has used, with a Reset button that starts the week's count over and, if the budget paused the Expert, resumes it. Its daily and 5-hour counts stay as they are.

**Self-hosting:** `EXPERT_WEEKLY_CREDIT_BUDGET_DEFAULT` sets the default budget, in credits (100 credits = $1; default `500`; `0` turns it off).

### Daily and 5-hour limits per Expert

You can also give an Expert a daily limit, a 5-hour limit, or both. Neither is set unless you set it, and both count the same spend as the weekly budget.

- When one is used up, the Expert says so in its chat, and its new runs are skipped until that limit resets; starting one of its runs by hand is refused with `409 Conflict`. A run that has already started isn't held up, so one waiting for your review or approval goes ahead as soon as you approve it. An Expert's limits, the weekly budget included, are checked when a run starts and nothing is set aside for it, so runs that are going at the same time can take the Expert past a limit by what they cost. Its schedules aren't paused, so they carry on by themselves after the reset. If the weekly budget is used up as well, the Expert pauses as for the weekly budget, and you resume it to continue.
- The daily limit resets at 00:00 UTC. The 5-hour limit resets every five hours, counted from 00:00 UTC on 1 January 1970, so its reset times move through the day. The Expert's page shows when each one resets.
- The Expert's page shows what each limit has used, with a Reset button that starts its count over at once.

### Approving further spending

Where spending approval is enabled, an Expert that has spent $2.50 in a week asks for your approval before it starts more work. Its new runs wait for review until you approve; one approval covers the rest of the week, and a declined run is stopped.

**Self-hosting:** approval needs the credit system on (`ENABLE_CREDIT=true`). `EXPERT_SPEND_APPROVAL_THRESHOLD_DEFAULT` sets the amount in credits (default `250`; `0` turns it off), and `EXPERT_SPEND_APPROVAL_WINDOW` counts it per `week` (the default) or per UTC `day`.

### Limits of an Expert a team owns

An Expert that belongs to a team in a company organization has the same weekly budget, daily and 5-hour limits and spending approval, and they count the work of all the team's members together.

- When its weekly budget is used up, it pauses for the whole team. While it is paused, for that or by a person, it runs no routine, workflow or paid tool, also not in a chat.
- Its limits are also checked before each paid tool it uses in a chat, and before each run of its routines. Runs that are left out for that are noted in the list of runs, once for each routine until the limit resets.
- When it needs approval to spend more, its new work is refused until someone approves; nothing waits for review. The people who manage the team's Experts can set the amount for each Expert, or turn the approval off for it. For now that works only through the API (`approval_threshold` in `PATCH /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/budget`): the web app has no field for it yet.
- Only the people who manage the team's Experts can set, reset and approve its limits, and resume it.
- Its thinking in a chat counts toward the chat allowance of the member who chats, not toward these limits. They count what its workflows and tools cost.
- The team can add up to 20 routines to one Expert, besides the ones it came with. Another one is refused with `400 Bad Request`.
- A routine's runs use the chat allowance of the member who is responsible for it: whoever switched it on, or last changed what it does. When that is used up, the run is skipped, and that member is told once for each reset. While that member has 15 tasks running or waiting, a run waits a few minutes.
- A routine can run once an hour at most. Times that come closer together are refused with `400 Bad Request`, looking at the first eight days. Of two that first meet after that, the later one is skipped. Neither limit is configurable.

### Results posted in an Expert's chat

An Expert posts the result of each finished run in its chat, up to 10 a day per Expert (UTC). Later results that day appear only in your activity feed. For an Expert a team owns, each member has 10 a day of their own, and a result goes into the chat the run was started from. Not configurable.

### Avatar generation

| Limit                          | Counted per | Resets                                    |
| ------------------------------ | ----------- | ----------------------------------------- |
| 10 generated avatars           | account     | 24 hours after the first one in the count |
| 15 seconds between generations | account     |                                           |

Failed generations count too. Past either limit, the request is refused with `429`, the message "Please wait before generating again. Limit: 10 avatars per day.", and a `Retry-After` header. Not configurable.

## Shared skill files

Skills can use files kept once in a shared folder, one folder for your own skills and one for each Expert's. A skill uses them in one of two ways:

- It lists files under `shared:` in its frontmatter and reads them from `_shared/` inside its own folder.
- Its instructions name them as `../_shared/<path>`, as skills kept side by side on disk do. It gets the whole shared folder beside it, with nothing to list.

A file a skill lists or names, itself or through a folder above it, cannot be deleted while the skill uses it. A file that only another shared file uses is not protected.

| Limit | Value |
|---|---|
| Files in one shared folder | 500 |
| Size of one shared file | 2 MB |
| All the files in one shared folder together | 20 MB |
| A skill's own files plus the shared files it uses | 20 MB |

An upload that would pass one of the first three limits is refused and the folder stays as it was. A skill over the last limit is not loaded, and Otto or the Expert is told why.

## Workflows

### Runs at once

You can have up to 25 runs of the same workflow running at once. More runs aren't refused: they wait in the queue as **Queued** and start as running ones finish.

- **Counted per:** account and workflow, whether a run was started by hand, by a schedule, by a trigger, by Otto or through the API.
- **Self-hosting:** `MAX_CONCURRENT_GRAPH_EXECUTIONS_PER_USER` (default `25`).

Across all your workflows, each of the Platform's executors (the servers that run workflows, on 10 workers each) also runs at most 5 of your runs at once. A run past that waits as **Queued** and is offered to an executor again after 30 seconds.

Sub-workflows, the workflows a run starts as one of its steps, count toward the 5 too. A run waiting on its sub-workflow keeps its worker, so each level of nesting may use one more worker than the level above it, and sub-workflows nest at most 4 levels deep. Your runs then hold at most 9 of an executor's 10 workers, so another account's run can always start. A fifth level fails with "Sub-workflows can be nested at most 4 levels deep".

- **Self-hosting:** `MAX_GRAPH_WORKERS_PER_USER` (default `5`), `NUM_GRAPH_WORKERS` (default `10`) and `GRAPH_RUN_REQUEUE_DELAY_SECONDS` (default `30`). Keep `MAX_GRAPH_WORKERS_PER_USER` at most `NUM_GRAPH_WORKERS` minus 5, so that one account's runs never hold every worker.

### Sub-workflows one workflow can load

A workflow can run other workflows as its steps, and those can run others again, so reading one reads its whole tree. One workflow loads at most 200 sub-workflows, holding at most 10,000 blocks and connections together and 10 MB of block settings and connection names.

- **Counted per:** workflow, over its sub-workflows at every nesting level, and over each version on its own. A sub-workflow the tree reaches twice is counted once.
- **What you see:** saving a workflow whose tree would pass the limit is refused with `400` and "This workflow's sub-workflows are too large to load together: at most 200 sub-workflows, 10,000 blocks and connections, and 10 MB of block settings and connection names." Nothing is saved, so you keep the version you had. A workflow stored before this limit existed, or whose sub-workflows have grown past it since, fails to open with the same `400`, because opening one reads its sub-workflows, and starting a run, a schedule or a trigger on it fails the same way; it is left out of a card grid, and of its own version history, rather than emptying either.
- Not configurable.

### Rows a File Read block sends on

With a delimiter set, a **File Read** block sends each row of the file on as an output of its own, and the steps after it run once per output. One run of the block gives at most 10,000 outputs. A row cut by the block's size limit counts once for each piece.

- **Counted per:** run of the block. Without a delimiter there is no such limit.
- **What you see:** the block fails before it sends anything on, with "The file would give 12,000 outputs, over the limit of 10,000. Set a row limit to read it in parts." If a size limit is set, the message also suggests raising it.
- Not configurable.

### Pull request files and review comments a GitHub block reads

With **Include PR Changes** on, a **Read Pull Request** block reads at most 3,000 changed files of a pull request, which is also the most GitHub lists for one. A **Get PR Review Comments** block reads at most 1,000 review comments, from the whole pull request or from the one review it names.

- **Counted per:** run of the block.
- **What you see:** a **Read Pull Request** block refuses a pull request with more than 3,000 changed files rather than return part of its changes, and reports an error if the changes, together with its other outputs, would pass 32 MiB once encoded. If the base or head commit changes while the block reads files, retry the block. A **Get PR Review Comments** block stops its list at 1,000 comments, or earlier if the comments would pass 32 MiB, and then its **Comments Truncated** output is true, so the workflow can tell the list is incomplete.
- **Not an atomic snapshot:** GitHub lists a pull request's files and comments in pages. The block checks each changed file against the head commit it first read and reads the head and base again at the end, but a push or base change undone while it reads can still slip through, and the pull request can move after the block finishes. The **Merge Pull Request** and **Create PR Review** blocks don't take a commit to check, so before approving or merging, read the pull request again and compare its `pull_request.head.sha` with the one you reviewed.
- Not configurable.

### Schedules

You can have up to 200 schedules, paused ones included. A new one past that is refused with a message saying you have reached the most one account can have; delete one to add another. If creating a schedule from a workflow's schedule dialog, in the library or the builder, gets no answer, trying again with the same details in the same tab returns the schedule the first try made instead of counting a second one. If your browser blocks site storage, that holds only until the page reloads.

Each schedule stores at most 1 MiB of inputs, measured as JSON (for a follow-up Otto set up, its message), and at most 10,000 items in them, where every list item, object field and plain value counts as one. A larger one is refused when it is created or edited, with a message saying it is too large or has too many items. Your schedules and your organization's may also store at most 64 MiB together, each string counted at the size the server holds it in and every other value as 64 bytes; a new schedule or an edit that would go past that is refused with a message saying how much they would store.

- **Counted per:** account for the number of schedules; schedule for its size; account and its organization together for what they store.
- **Self-hosting:** `MAX_SCHEDULES_PER_USER` (default `200`), `MAX_SCHEDULE_PAYLOAD_BYTES` (default `1048576`), `MAX_SCHEDULE_PAYLOAD_VALUES` (default `10000`) and `MAX_SCHEDULE_STORAGE_BYTES` (default `67108864`).

### Library folders

You can have up to 1,000 folders in your library, nested at most 32 levels deep. Deleted folders don't count. A new folder past either limit is refused, and so is a move that would put any folder deeper than 32 levels. Deleting folders you no longer need makes room for another.

- **Counted per:** account.
- **What you see:** `400` and "You can have at most 1,000 folders. Delete the ones you no longer need to make room." or "Folders cannot be nested more than 32 levels deep".
- Not configurable.

### Generated workflow images

The Platform generates a picture for each workflow you add to your library, sub-workflows included, and for a marketplace listing when you ask it to. It generates up to 25 a day.

- **Counted per:** account. The count starts over 24 hours after the first image in it. Failed generations count too; a workflow that already has a generated picture keeps it, and that doesn't count.
- **What you see:** past the limit, a workflow you add has no picture, and generating one for a listing is refused with `429` and "Limit: 25 generated agent images per day."
- Not configurable.

### Emails to yourself

The **Send Email To Me** block emails your own account address from the Platform, up to 20 times a day.

- **Counted per:** account, from every workflow and chat that runs for it. The day starts at 00:00 UTC. A send the mail service refused doesn't count; one whose outcome it didn't confirm does, since it may have arrived.
- **What you see:** past the limit, the block sends nothing, and its `error` output says "Already sent 20 emails to this account today, the most allowed in a day. Try again after midnight UTC."
- **Self-hosting:** `OWNER_EMAIL_DAILY_LIMIT` (default `20`; `0` allows none).

## Sandboxes

### Sandboxes running at once

Otto and your Experts run code and use a computer in sandboxes, and so do some blocks, such as code execution and Claude Code. Up to 10 of your sandboxes can run at once; a paused one doesn't count until it is woken.

- **Counted per:** account. Only sandboxes on the Platform's own E2B account count: a block that uses an E2B key you added is neither counted nor refused.
- **What you see:** a new sandbox past the limit isn't started, with "Too many sandboxes are running on your account: 10 at once is the most. Wait for one of your tasks to finish, then try again." In a chat, the reply ends with that message; starting a computer's desktop from a chat or an Expert's page is refused with `429` and the same message.
- **Self-hosting:** `E2B_ACCOUNT_SANDBOX_LIMIT` (default `10`; `0` turns it off). `E2B_DEPLOYMENT_SANDBOX_LIMIT` caps the sandboxes of everyone together (default `0`, no cap); past it a start is refused with "Too many sandboxes are running right now. Please try again in a few minutes."

## Search

### Search across the Platform

The search box that searches everything in your account allows 120 searches a minute.

- **Counted per:** account. Each minute starts on the clock minute.
- **What you see:** `429`, with "Rate limit exceeded (120 requests per 60s). Try again shortly." and a `Retry-After` header.
- Not configurable.

### Store search

| Searching  | Limit        | Counted per |
| ---------- | ------------ | ----------- |
| Signed in  | 120 a minute | account     |
| Signed out | 30 a minute  | IP address  |

- Each minute starts on the clock minute.
- **What you see:** `429`, with "Store search rate limit exceeded (120 requests per 60s). Try again shortly." (30 when signed out) and a `Retry-After` header.
- **Busy minutes:** store search matches on meaning as well as on words. In a minute when all searches together have used the Platform's budget for matching on meaning, new searches match on words alone until the next minute.

**Self-hosting:** `PUBLIC_SEARCH_USER_REQUESTS_PER_MINUTE` sets the limit per signed-in account (default `120`), `PUBLIC_SEARCH_REQUESTS_PER_MINUTE` the limit per IP address for signed-out searches (default `30`), and `PUBLIC_SEARCH_EMBEDDINGS_PER_MINUTE` the budget shared by all searches (default `1000`; `0` makes store search match on words alone). Signed-out searches are counted per visitor only when the frontend can tell visitors apart; see [Client IP Addresses](client-ip.md).

## Plans and billing

### Billing page and plan changes

Loading your plan, previewing a plan change, and every request about a free trial (checking, starting, confirming, cancelling or resuming it) or a plan activation (previewing, confirming or checking it) share one limit of 60 requests a minute.

- **Counted per:** account. Each minute starts on the clock minute.
- **What you see:** `429`, with "Subscription status rate limit exceeded (60 requests per 60s). Try again shortly." and a `Retry-After` header.
- Not configurable.

### Free trial places

AutoGPT Cloud may limit how many free trials run at the same time. When every place is taken, the trial isn't offered, and starting one is refused with `409 Conflict` and "The trial is full right now. Please check back later."

Opening the card page keeps a place for you for 30 minutes. If a prepaid card is refused there, your place is kept for another 30 minutes while you try a different card.

## Onboarding

### Personalizing your account

When you tell the Platform about yourself during onboarding, by voice or typing, it uses AI to personalize your account. On AutoGPT Cloud, an account without a plan can do this 10 times an hour and 30 times a day.

- **Counted per:** account. The hour starts on the clock hour, and the day at 00:00 UTC. Sending the same answer again doesn't count while it is being processed or once it has been, though a retry after a failure does; a skipped step doesn't count.
- **What you see:** `429`, with "You have made several personalization attempts. Your progress is saved; please try again later." and a `Retry-After` header.
- Not configurable, and off on a self-hosted install.

### Recordings in progress

When you answer onboarding by voice, your recording uploads while you talk. You can have 3 recordings in progress at once.

- **Counted per:** account. A recording stops counting as soon as you finish or discard it, and one you abandon — by closing the tab while recording — stops counting 6 hours after its last upload.
- **What you see:** the recording ends with "Part of your recording didn't reach us." Onboarding retries the upload for about 12 seconds first, and doesn't show the reason, so finish or discard a recording you left in progress and record again. The API answers `429`, with "You have 3 recordings in progress. Finish or discard one before starting another." Recording one answer at a time, as the app does, never reaches this.
- Not configurable.

### Interview with Otto

When onboarding offers an interview with Otto, typed or as a voice call, the interview has limits of its own, separate from your plan's chat allowance. On AutoGPT Cloud they apply to every account, whatever its plan, and they are off on a self-hosted install.

- **Typed messages:** 20 an hour and 32 a day, counting each message that starts a reply. Otto's opening question isn't counted. Over the limit you see `429`, with "You have sent a lot of messages in a short time. Your progress is saved; please try again later." and a `Retry-After` header.
- **Calls:** a voice budget of $0.50 per account for the interview, configurable with `VOICE_INTERVIEW_USER_BUDGET_USD`. What each call costs counts against it, and so does turning the call into a transcript afterwards. It doesn't come back with time. A call starts while at least $0.10 of it is left, and a call in progress ends when the budget runs out.
- **Starting calls:** 10 starts an hour and 30 a day, counted at each start, whether or not the call connects. Configurable with `VOICE_INTERVIEW_HOURLY_STARTS` and `VOICE_INTERVIEW_DAILY_STARTS`. A new start ends your earlier one if its call never began.
- **What you see once the voice budget is spent:** `429`, with "You have used your voice time with Otto. Your progress is saved; you can type instead." and no `Retry-After` header, since waiting doesn't bring it back. The app offers typing instead.
- **What you see over the start limit:** `429`, with "You have started several voice calls. Your progress is saved; you can type instead, or call again later." and a `Retry-After` header. The app says when you can call again.
- **Counted per:** account. For typed messages and call starts, the hour starts on the clock hour, and the day at 00:00 UTC. The voice budget has no window: it counts everything the account has spent on calls, and resets only after a year with no calls.
- **Correcting the interview from the profile card:** what you change on the profile card at the end can correct Otto's take on the interview up to 3 times per interview, typed or a call. Each correction runs your plan again and counts as one of the [personalization attempts](#personalizing-your-account). Editing stops after the third, and for a typed interview also once 24 hours have passed since it last changed: a later finish answers with the take as it stands and costs nothing. Not configurable.

Across all accounts, the Platform also limits live calls at once (`VOICE_INTERVIEW_MAX_CONCURRENT`, 25 by default) and what calls may cost in a day (`VOICE_INTERVIEW_DAILY_BUDGET_USD`, $25 by default). Past either, a call is refused with `503` and a `Retry-After` header: "All voice lines are busy. Please try again shortly." or "Voice calls are paused until tomorrow. You can type instead." These apply on a self-hosted install too.

## Connecting integrations

### Sign-in with a code

Some integrations connect by showing a code to enter on the provider's site.

- **Starting:** once every 3 seconds per account and integration. Sooner is refused with `429` and "A device authorization was just started. Please wait a moment."
- **Checking for approval:** at most as often as the provider asks, every 5 seconds unless it says otherwise. A sooner check isn't refused: the answer is `slow_down`, as the provider would give.

Neither is configurable.

## Notifications

### Phones that get notifications

Up to 10 phones can be signed up for push notifications on one account. Signing in again on a phone already signed up doesn't count again.

- **Counted per:** account. Signing out of the app on a phone frees its place. A phone whose sign-in has ended, for example a lost phone whose session expired, stops counting the next time any of your phones signs up.
- **What you see:** a new phone past the limit gets no notifications, and signing it up is refused with `400` and "Device limit of 10 per user reached".
- Not configurable.

### Tasks on the iPhone lock screen

Up to 20 tasks at once can follow their chat on an account's iPhone lock screens. A task's step changes reach the lock screen at most once every 5 seconds; its last state always arrives.

- **Counted per:** account. A task leaves the count when it ends, when its chat is deleted, when the phone that started it signs out, or 12 hours after the phone last checked in for it. A task waiting on you keeps its place until one of those happens.
- **What you see:** a task past the limit stays in the app only, and the phone's request is refused with `400` and "Live activity limit of 20 per user reached".
- Not configurable.

## Signing in and account emails

### Account emails

When the Platform requires new accounts to verify their email address:

| Limit                                                                                               | Counted per   | What you see                                                      |
| --------------------------------------------------------------------------------------------------- | ------------- | ----------------------------------------------------------------- |
| 5 sign-ups and **Resend email** clicks together, per 10 minutes                                     | IP address    | `429` and "Too many attempts. Please try again in a few minutes." |
| 1 verification email per 10 minutes, from signing up or signing in                                  | email address | No new email is sent; use the one you already have                |
| 1 set-password email per 10 minutes, when you sign up again with an address that isn't verified yet | email address | No new email is sent; use the one you already have                |

The 10-minute windows for the first row start on the clock: at :00, :10, :20 and so on. **Resend email**, and **Verify email address** on an invitation, aren't held to the per-address limit; they wait 60 seconds between clicks instead. None of these are configurable. A self-hosted install requires verification only with `AUTH_REQUIRE_EMAIL_VERIFICATION=true` on the frontend.

### Signing in and resetting a password

| Action                      | Limit                            | Counted per   |
| --------------------------- | -------------------------------- | ------------- |
| Signing in                  | 3 per 10 seconds                 | IP address    |
| Signing in                  | 5 failed attempts per 10 minutes | email address |
| Requesting a password reset | 3 per 60 seconds                 | IP address    |
| Requesting a password reset | 1 per 10 minutes                 | email address |

- A successful sign-in gives its attempt back, so only failed sign-ins count toward the 5.
- The per-address limits apply whether or not the address has an account, so a refusal says nothing about which addresses do.
- Each window starts on the clock, and these limits cover the sign-in and reset-password pages as well as the API paths below.
- **What you see:** `429`, with "Too many attempts. Please try again in 3 minutes." — the wait named in seconds under a minute — and an `X-Retry-After` header in seconds.
- Where the Platform has no IP address for the caller, only the per-address limits apply; see [Client IP Addresses](client-ip.md#signing-in). None of these are configurable.

### Confirming a sign-in with an emailed code

When you continue with a sign-in provider such as Google or Microsoft, and an account already uses your email address, the Platform may email you a 6-digit code before that provider joins the account. It doesn't when the provider runs your mailbox (Gmail through Google, Outlook.com through Microsoft). You type the code into the login page that asked for it.

| Limit                                                                      | Counted per   | What you see                                                                                              |
| -------------------------------------------------------------------------- | ------------- | --------------------------------------------------------------------------------------------------------- |
| 5 codes in each clock hour, from sign-ins and **Send a new code** together | email address | The login page says several codes have already gone to the address, and no new one is sent                |
| 20 wrong codes in a 30-day window                                          | email address | The sign-in ends, and no code goes to the address until the window ends: log in the way you usually do    |
| **Send a new code** once a minute                                          | sign-in       | `429` and "Wait a moment before asking for another code."                                                 |
| 5 tries per code                                                           | sign-in       | After the fifth wrong code the sign-in ends: sign in again for a new code                                 |
| 10 code checks a minute                                                    | IP address    | `429`, with "Too many attempts. Please try again in 1 minute." — the wait named in seconds under a minute |

- A code expires after 10 minutes, works once, and only in the browser that started the sign-in. A code that couldn't be sent doesn't count toward the five an hour.
- The hour and the minute start on the clock, and the 30-day windows are fixed too, not rolling. None of these are configurable.

### Account emails in total

Every email the Platform sends to sign you in or to confirm a change to your sign-in (verification, set-password, password reset, email change, sign-in codes, and the note that a sign-in method was added) also counts toward two limits, whichever page or action asked for it:

| Limit               | Counted per       |
| ------------------- | ----------------- |
| 20 emails an hour   | email address     |
| 300 emails a minute | everyone together |

- The hour and the minute start on the clock. Normal use stays well under both.
- **What you see:** past either limit, the email isn't sent. Neither limit is configurable.

### The authentication API

Requests to the authentication API under `/api/auth/` are limited per IP address and path:

| Paths                                                          | Limit              |
| -------------------------------------------------------------- | ------------------ |
| `/sign-in/*`, `/sign-in-code/*`, `/sign-up/*`, `/change-email` | 3 per 10 seconds   |
| `/request-password-reset`, `/send-verification-email`          | 3 per 60 seconds   |
| Every other path                                               | 100 per 10 seconds |

Each path counts on its own. A path allows that many requests in a row, and starts counting again once a whole window has passed since the last request it let through. Past the limit, the answer is `429` with `{"message":"Too many requests. Please try again later."}` and an `X-Retry-After` header in seconds.

Opening an admin page reads your role from your signed session cookie and counts toward none of these. Once that cookie has expired (it lasts five minutes), the frontend asks `/get-session` on your behalf, and that request is counted the same way as your own, by your IP address, when the authentication API can tell it. Where it can't (behind a proxy not listed in `TRUSTED_PROXIES`, or on a direct install whose browsers send no `X-Forwarded-For`), every visitor's lookups share one count; see [Client IP Addresses](client-ip.md). If that lookup is refused, for example past this limit, the admin page sends you to Home until a lookup is allowed again.

These limits apply to production builds of the frontend and aren't configurable. On a self-hosted install behind a reverse proxy, see [Client IP Addresses](client-ip.md).

## Closing your account

### Telling us why you're leaving

Where you can close your account yourself, the **Delete account** dialog asks why you're leaving and may suggest an alternative. Opening the dialog, your answer and each click on a suggestion are recorded anonymously, up to 20 times an hour.

- **Counted per:** account. The hour starts on the clock hour.
- **What you see:** nothing. Past the limit, the Platform stops recording them, and closing your account works as before. The API answers `429` with "Too many answers. Try again later.", without a `Retry-After` header.
- Not configurable.

## The External API

### API v2

Every call to [API v2](integrating/api-guide.md) shares one limit, on top of the lower limits on a few endpoints and on presenting a credential, which [Errors, rate limits, and pagination](integrating/api-conventions.md#rate-limits) lists:

| Caller                                                     | Limit                 | Counted per |
| ---------------------------------------------------------- | --------------------- | ----------- |
| With an API key or an access token                         | 200 requests a minute | account     |
| Without one                                                | 5 requests a minute   | IP address  |
| Without one, reading the API's own docs and OpenAPI schema | 60 requests a minute  | IP address  |

- Each minute starts on the clock minute. Responses carry their place in the window in `X-RateLimit-*` headers, and a `429` adds `Retry-After`; a refusal of a credential that keeps failing carries `Retry-After` alone.
- A request that presents a credential is also counted before the credential is checked, per credential at each IP address, so repeated failures are refused without the cost of checking them.
- **Self-hosting:** behind a reverse proxy, list it in `TRUSTED_PROXIES` on the backend, so the per-IP counts see each caller rather than the proxy; see [Client IP Addresses](client-ip.md#limits-on-the-external-api).

### API v1

The deprecated v1 has no limit across all calls. Instead, its endpoints share two counts per account:

| Endpoints       | Limit                 |
| --------------- | --------------------- |
| `GET` endpoints | 300 requests a minute |
| Every other one | 30 requests a minute  |

- Each minute starts on the clock minute. Responses carry `X-RateLimit-*` headers, with `X-RateLimit-Reset` as a Unix time.
- **What you see:** `429`, with "Rate limit exceeded for scope 'read'. Retry after …s." (`'execution'` on the 30-a-minute tier) and a `Retry-After` header.
- Not configurable.

### Running a block on its own

Running one block directly, through v1's `POST /blocks/{block_id}/execute` or the same path in the Platform's own API, allows 4 runs at once per account on each of the Platform's servers. A fifth is refused with `429` and "You already have 4 blocks running. Wait for one to finish, then try again." Each server runs at most 32 such runs at once, from all accounts; past that, a run is refused with `503` and "Block execution is temporarily unavailable; please try again later." A run may take 300 seconds, or longer for a block whose own work takes longer: 30 minutes for the AI text, music and video blocks, Claude Code, code execution, Replicate and crawls, and for blocks that wait on longer work, the time they allow themselves (up to 3 hours 5 minutes for Exa, 6 hours 5 minutes for AutoPilot). It gets `504` after that. A run may also use 1 GB of memory and return 32 MB of output (`400` past either). Not configurable.

### MCP clients registering themselves

MCP clients [register themselves to sign in](integrating/mcp-server.md#sign-in-with-oauth) at `POST /api/oauth/register`, unless an install sets `OAUTH_DYNAMIC_CLIENT_REGISTRATION=false`. Registrations there are limited:

| Limit                     | Counted per                                   |
| ------------------------- | --------------------------------------------- |
| 10 registrations an hour  | IP address                                    |
| 500 registrations an hour | everyone together                             |
| 100 registrations an hour | IP address, for a verified client's callbacks |
| 500 registrations an hour | verified client                               |

- A registration whose redirect URIs are all one verified client's callbacks (`OAUTH_VERIFIED_CALLBACK_CLIENTS`, by default Google Antigravity's Remote Agents) counts only against the last two. Such a client registers from its own servers, for many people behind a few addresses. Its registrations can't use up anyone else's, nor one verified client's another's. A redirect URI must equal a listed one exactly: another path, a subdomain, plain http, or a mix of two clients' callbacks keeps the first two limits.
- Each hour starts on the clock hour. A request counts whether or not it registers a client, so one refused for its client metadata counts too.
- **What you see:** `429`, with "Rate limit exceeded (10 requests per 3600s). Try again shortly." (500 for the shared limit, 100 or 500 for a verified client's) and a `Retry-After` header.
- A client registers by calling the backend directly, so its IP address is the one [the backend](client-ip.md#the-backend) reads. None of these limits is configurable.

### MCP clients identified by a metadata document

When a client identifies itself with a [Client ID Metadata Document](integrating/oauth-guide.md), unless an install sets `OAUTH_CLIENT_ID_METADATA_DOCUMENTS=false`, a client ID this server hasn't seen before is fetched from the client's site and stored, and those are limited:

| Limit                   | Counted per                                  |
| ----------------------- | -------------------------------------------- |
| 10 new clients an hour  | signed-in user                               |
| 500 new clients an hour | everyone together, except on a verified host |

- A verified client ID counts only against its user: one on a host in `OAUTH_VERIFIED_CLIENT_HOSTS` (by default claude.ai and chatgpt.com), or listed exactly in `OAUTH_VERIFIED_CLIENT_IDS` (by default Google Antigravity's and Muse's documents). Only its publisher can put a document there, so accounts working together can't use up the shared limit to keep those clients out.
- Each hour starts on the clock hour. A new client ID counts whether or not its document can be used, so one that fails counts too. Fetching a stored client's document again, once its copy is stale, doesn't count. When a new client's host can't be reached, the same answer comes back for a minute without counting again.
- The count happens when the consent page or the setup wizard opens, or when the user authorizes. When it can't be made, because Redis is unavailable, the new client is refused with `503`.
- **What you see:** `429`, with "Rate limit exceeded (10 requests per 3600s). Try again shortly." (500 for the shared limit) and a `Retry-After` header. Neither limit is configurable.

## Not on this page

- Limits of other services that blocks and Otto use, such as an AI provider's own rate limits. Their errors are passed on as they come.
- Size limits, such as the largest file you can upload or the storage that comes with your plan.
