# Tasks and the new Home: design pass

The design pass (SECRT-3926) compared the build with the prototype moment by moment on Home, in the chat and in the task email, at 360, 390, 660 and 1280 px wide, on a local stack with made-up accounts and tasks. Four rounds of fixes followed. Rounds 1 to 3 were each checked again by hand on the running app; round 4 was checked by its tests and in the final screenshots. Each line below is one difference: what was found, then what was done. "Fixed" names the commit in the tasks pull request (#17771); "kept" says why the build stays as it is. The names in it (Max, Frankie) are made-up Experts from the capture.

How the build works now is in [tasks-and-home.md](tasks-and-home.md). The final screenshots of each moment are in the [screenshot gallery](../../autogpt_platform/frontend/pr-screenshots/tasks-and-home/README.md).

## Home

- **home-1** Long button labels on cards (a next step, a sign-in, a retry) were clipped at both ends on phones. Fixed in a7371dafb9: a long label takes its own row.
- **home-2** "Message <name>" in a teammate's sheet was clipped with a long name. Fixed in a7371dafb9: the name truncates inside the button and the button's spoken name keeps the whole name.
- **home-3** Home offered an idea and said nothing was new while a task was still working. Fixed in a7371dafb9: the working line wins, and no idea shows until the work is done.
- **home-4** The prototype shows a card for the first task while it runs; Home shows only asks and results. Kept: Home does not receive working tasks with their steps, and showing work in progress on Home is a product call.
- **home-5** A task was named after its first to-do item on Home, in the sheets and in the email. Partly fixed in 7110341e61 and 6702691e02: the fallback title is now what the person asked. Kept for a decision: letting the model name a task that is still open, since a written title could claim progress the task has not made.
- **home-6** Home named an Expert's job differently from the rest of the product. Fixed in 72ffb25fda and a7371dafb9: Home uses the same job title.
- **home-7** The team row ranked a working Expert above a new result, so its counts disagreed with the cards. Fixed in 72ffb25fda and a7371dafb9: needs you, then new result, then working, on the server and the page.
- **home-8** The stepper's chips cut every task title. Fixed in a7371dafb9: each chip is a short tag ("Frankie's sign-in", "10 folders") and its spoken name carries the full title.
- **home-9** A group of approvals asked "OK to create library folder, all 10?". Fixed in 6818ebd188: "OK to create these 10 library folders?".
- **home-10** Result counts said "sent" for actions that send nothing. Fixed in f0ec5bf1db and a7371dafb9: the count uses the action's own past verb ("8 created, 2 not created").
- **home-11** The grouped answer's confirmation said the actions were done when they had only been approved. Fixed in a7371dafb9: "8 folders approved. <name> is on it.", and the result card later says what came of them.
- **home-12** A card with a generic ask did not say which task it was for, and a sign-in did not name the app. Partly fixed in a7371dafb9: sign-in, stuck and open-question cards name their task. The app is named since the third pass: the card reads the app from the sign-in's answer ("Connect Reddit so I can read new posts?").
- **home-13** Starter rows and the all-cards list cut titles to one line. Fixed in a7371dafb9, then r2-2: titles wrap.
- **home-14** Long names and roles were cut in a card's byline. Fixed in a7371dafb9: they wrap.
- **home-15** Team row lines lost their numbers on phones. Fixed in a7371dafb9: the line wraps to two lines.
- **home-16** A teammate's sheet showed a step under "Working now", never the task. Fixed in 72ffb25fda and a7371dafb9: each working task by its title, then what it is doing.
- **home-17** A teammate's sheet left out what they finished. Fixed in a7371dafb9: a "Finished this week" section.
- **home-18** The right-hand pane's note repeated a step or read "Waiting on you: You to ...". Fixed in fcfac05a41 and a7371dafb9: the note is dropped when it repeats, and the waiting line reads "Waiting on you to connect an account".
- **home-19** The result email named the file twice. Fixed in 5f19946d12: only the files line stays.
- **home-20** The needs-you email said "Your OK on 1 action" while Home named the action. Fixed in 5f19946d12: one waiting card is named by its question.
- **home-21** The result email left out the next step the Expert offered. Fixed in 5f19946d12: one line offers it.
- **home-22** First-week headings ("Your first result is ready") are generic in the build. Kept: the build's lines are true on any day, and a first-week wording is a product call.
- **home-23** The starter card has no plan, reason pill or time beside it. Kept: suggested tasks carry no steps, so the pane would be made up; the reason shows when a suggestion has one.
- **home-24** A result card shows the steps, not a preview of the file. Kept: a preview needs the file read on Home, a product call.
- **home-25** The list of every card was a small popover titled "Waiting for you". Fixed in a7371dafb9: titled as the heading counts it; the popover stays, as the code decides how.
- **home-26** Muted text on Home was below the contrast minimum. Fixed in a7371dafb9: text that carries information uses the secondary tone. The shared sheet description stays as is and is flagged to the design system.
- **home-27** Home's sheets slid in under reduced motion. Fixed in a7371dafb9: the sheet has a still option that Home uses; every other sheet is unchanged.
- **home-28** The list of every card was a dialog with no name. Fixed in a7371dafb9: named by its heading.
- **home-29** An answer given offline showed a spinner and no word that it waits. Fixed in a7371dafb9: "You're offline. Your answer goes when you're back online.", read out since r4-5.
- **home-30** Some spoken names did not start with the visible words. Fixed in a7371dafb9: the visible words come first.
- **home-31** Two asks in one sheet had buttons with the same spoken name. Fixed in a7371dafb9: each button is described by its task.

## Chat

- **chat-1** An idle open task read as running and promised an email that would never come. Fixed in 72ffb25fda and 8295bd64e5: the card is live only while a turn runs; otherwise no leave line and nothing moves.
- **chat-2** "Give it to someone else" opened off the screen on phones. Fixed in 8295bd64e5: one menu with a "Give it to" group that stays on screen.
- **chat-3** A next step offered above the end of the chat had no pointer at the end. Fixed in 8295bd64e5: the end of the chat points to it.
- **chat-4** The card was named after the first to-do item. Same root and same partial fix as home-5.
- **chat-5** "Decided: 1 sent." for a folder. Fixed in f0ec5bf1db and 8295bd64e5, with home-10.
- **chat-6** "Result: Finished" said nothing. Fixed in 72ffb25fda and 8295bd64e5: a plain result line is left out, and the files and the decision stay.
- **chat-7** A needs-you card read "Your answer" with nothing to act on. Partly fixed in 8295bd64e5: the Expert says it ("I need your answer."). Kept: a "Go to the question" link, because the question and sign-in rows have nothing to jump to yet.
- **chat-8** "I'll email you" was the Expert's promise for an email that may not be sent. Fixed in 8295bd64e5: the line promises an email only when alerts are on and the address is verified, else says it will be on Home. Followed up after the design pass in 12640c0215 and d0afea44eb, since those two checks missed the product mail audience and the other checks the sender makes: the chat's task list now answers whether Otto's email can reach the person (`email_reachable`, from the sender's own checks), and the line promises an email only when it says yes, else says the result will be on Home.
- **chat-9** Arriving at a card drew a heavy outline that hid the arrival mark. Fixed in 8295bd64e5 and r2-14: focus still moves to the card, and the soft mark shows and fades.
- **chat-10** A stopped card still spun its step. Fixed in 8295bd64e5: steps are still unless the card is live, and a cancelled card closes its list.
- **chat-11** Ten approvals in the task's chat have no grouped card as on Home. Kept: it needs the grouped card moved to a shared place and answered through Home's path, larger than this pass. Rows no longer cut their labels (r2-5) and one approval asks its own question (chat-23).
- **chat-12** In an Expert's chat, approval lines name Otto as the one carrying on. Kept: this is today's copy and shows with the flag off, which must match today; to fix in its own change on the main line.
- **chat-13** Muted text in the card was below the contrast minimum. Fixed in 8295bd64e5: text people read uses the secondary tone; the track's coming stages stay muted on purpose.
- **chat-14** The handover message to the new Expert ran together. Fixed in 946f8e9961: paragraphs, and no line that repeats the title.
- **chat-15** A repeat's button said the time on the 24-hour clock while the card used 12 hours. Fixed in 208ddda08f.
- **chat-16** The stuck box repeated the title or a step instead of what went wrong. Fixed in 8295bd64e5: it names the action that failed, else where it stopped.
- **chat-17** No loading form for the chat's card. Kept (minor): telling a task-starting reply from a plain one needs more work than the gain.
- **chat-18** The card's error form showed the server's words and three buttons. Fixed in 8295bd64e5: "Couldn't load this chat's tasks." and "Try again".
- **chat-19** A long name left the to-do list's chevron on its own line. Fixed in 8295bd64e5: "To-do list" without the name when the name is long.
- **chat-20** A scheduled repeat said "No to-do list yet." Fixed in 8295bd64e5.
- **chat-21** Otto's pointer card said the task runs in the other chat after it was done. Fixed in 8295bd64e5: "The result is in <name>'s chat." with the result.
- **chat-22** "Try again" left the old "Keep going" note in the chat. Fixed in febd46ac1b and 8295bd64e5: its own note.
- **chat-23** One approval's heading was "Your OK on 1 action". Fixed in 8295bd64e5: the approval's own question.
- **chat-24** Heading levels inside the card's approvals, and an empty list. Partly fixed in 8295bd64e5: the right heading level. Kept: the empty list is a live region that must exist before it fills.
- **chat-25** Saying yes or no to a next step leaves no words in the chat. Kept: the scheduled card is the answer to a yes; a reply per answer is a product call.
- **chat-26** Otto's starter task runs in Otto's own chat. Kept: a suggestion with no Expert is Otto's task by design; who takes it is a product call.
- **chat-27** Some prototype chat pieces are not built (a separator, a "Back to Home" link, a progress pill, a file preview). Kept: the status track and the existing chat chrome carry the same facts, and the code decides how.
- **chat-28** One change to held actions shows with the flag off. Kept: it fixes a bug where a repeated action stayed waiting; said in the pull request.

## Round 2, from checking round 1 on the running app

- **r2-1** "Your team" broke over two lines beside a long summary on phones. Fixed in 502896bd0e.
- **r2-2** Starter rows still cut at two lines on small phones. Fixed in 489ab51288: no clamp on the three titles.
- **r2-3** Stepper chips showed the same label for different cards. Fixed in fbce04a922 and e53c2b17f8: repeated tags are told apart ("Frankie's 2nd sign-in").
- **r2-4** Focus rings on team cells were clipped on phones. Fixed in f22177ecca: the ring is drawn inside the cell.
- **r2-5** Ten approvals in a task's chat cut their button labels on phones. Fixed in ec19a9812e and 4506e88163: buttons go under the headline when the row is narrow; the chat's queue with the flag off is unchanged.
- **r2-6** The trial receipt's buttons sat at the bottom of the pane, below the first screen. Fixed in edec0f8712.
- **r2-7** Pointer cards pulsed when nothing ran. Fixed in b5e037e518: only while the other chat runs a turn, never while waiting on the person.
- **r2-8** Long Expert names were cut in chips, the menu and the sheet. Partly fixed in fbce04a922 and 0f108956a6: chips use the first name and the rest wrap. Kept: the team cell truncates the name, since the row is a strip of fixed cells and the full name heads the sheet.
- **r2-9** Loading skeletons pulsed under reduced motion. Fixed in f5fe26f0ed: a still option on the skeleton, used by the two task skeletons; flagged to the design system as a default.
- **r2-10** The all-cards list touched the left edge on small phones and ran past the bottom on a short desktop. Fixed in 1de47f76ff.
- **r2-11** A result's file name was cut. Fixed in eee095dda1: it wraps.
- **r2-12** The capture tour did not apply reduced motion and kept old full-page shots. Fixed in the tour (not product code).
- **r2-13** The all-cards list said "Needs you" and counted results. Fixed in 856e4bff8a: it counts asks as the heading does and names what it holds.
- **r2-14** The arrival mark was invisible while the card had keyboard focus. Fixed in dd825e9f46, with a journeys check on the mark's colour.
- **r2-15** Grouped asks doubled plurals for some real actions ("workflowses"). Fixed in bbbe9c5abb: each action has its own grouped wording, else the ask is counted.
- **r2-16** "Finished this week" listed tasks of any age. Fixed in 7951cfff3d.
- **r2-17** Two chips read "Frankie's sign-in" side by side. Same as r2-3, fixed in fbce04a922.
- **r2-18** The email screenshots predated the email fix. Fixed by rendering them again (not product code).

## Round 3, from checking round 2 on the running app

- **r3-1** A focused row in the all-cards list had its ring cut on both sides. Fixed in 20e3df18b8: the ring is drawn inside the row.
- **r3-2** The first and last rows of the list sheets lost the edge of their ring. Fixed in f8fc37bc87: the ring is drawn inside the row.
- **r3-3** On phones, Tab to a teammate just past the row's edge left the cell under the fade. Fixed in 25f707085c and 715f11a87a: the cell scrolls into view and the fade hides while a cell has keyboard focus.
- **r3-4** Home's loading form scrolled sideways on small phones. Fixed in 05715dece6.
- **r3-5** After a task was given to someone else, the old chat's pointer pulsed for up to half a minute after the new Expert stopped. Fixed in 6864b0b24b: the old chat reads more often while the other chat runs.
- **r3-6** Rows in a teammate's sheet could not be opened. Fixed in f3f4c6f13a: each opens its chat at the task.
- **r3-7** On the trial's last day with nothing done, a long name cut the "Give ... this task" button. Fixed in 627f992357: the first name on the button, the whole name in its spoken name.
- **r3-8** Two tests could no longer fail. Fixed in 16d5c4f99b.
- **r3-9** The task email lowercased a next step that starts with a name. Fixed in 7c2628626b: one casing rule for Home, the chat and the email.
- **r3-10** The sheet's still option had no test. Fixed in df4482f3fa.
- **r3-11** A code comment sat above the wrong line. Fixed in b21cd7ce6d.
- **r3-12** A test run could fail after a test's teardown (existing before this pass). Fixed in 05df7a04b5.
- **r3-13** One journey failed one run in three on a known chat reconnect answer (existing before this pass). Fixed in f164511028.

## Round 4, from checking round 3 on the running app

- **r4-1** In the sheets and the trial receipt, a row's focus ring and hover fill sat right on its end label ("Today", "Thu"). Fixed in 28ed271814: rows have the same padding as the all-cards list, and the row's words still line up with the sheet's title.
- **r4-2** In the all-cards list, when Tab wrapped from the last row to the first (or back), the focused row stayed out of view. Fixed in 5a9377b7a3: a row scrolls into view when it takes focus.
- **r4-3** A sheet row's spoken name began with the Expert's face ("Max, AI Expert ..."). Fixed in 28ed271814: the face is decorative, a row is named by its task, and lists that mix Experts end the name with whose task it is.
- **r4-4** With the flag off, Home left the space under the message box empty for up to 5 seconds while the flag service answered. Changed at hand back: Home draws today's Home at once, as before, and the tasks Home takes its place only once the flag answers on. The cost falls on the test group: on a load where the flag has not answered yet, an account with tasks on sees today's Home for a moment before the tasks Home. `home_viewed` is still sent once per visit: when today's Home counted the view first, the tasks Home does not count it again.
- **r4-5** The line that says an answer waits for the network was never read out. Fixed in 2e2cd7370c: it appears in a polite live region that is always there.
- **r4-6** In the chat that handed a task over, the pointer card said "I need your answer." in the Expert's voice. Fixed in c7170845a2: the pointer reports the fact ("Waiting on your answer"); the Expert speaks only in its own chat.

## Noted during the build, before the comparison

- On phones the team row showed three teammates with no hint of more. Fixed during the build: the row scrolls sideways with a fade at the edge while more teammates are off screen (and, since r3-3, the fade hides while a teammate has keyboard focus).
- A time in a fact ("8:00 AM") could break over two lines. Kept: in the build no live card writes a time into its facts (that wording exists only in a story fixture); if one ever does, the fix is a non-breaking space before AM or PM.
- The question heading is a little larger than the prototype's, the checkboxes a little smaller. Kept: both come from the design system's type and checkbox sizes, and the code decides how.
- At 660 px the stepper sits under the heading, not beside it. Kept: at that width the two do not fit side by side, so the stepper wraps below the heading and stays whole.
- The prototype's hover that previews "try it in the draft" on a headline is not built. Kept: a prototype detail with no counterpart in the build's cards.
- Sheets slid from the right on phones (the prototype slides them up from the bottom). Fixed during the build: a bottom sheet on phones and a side sheet on desktop.
- The team row changes only when Home reads the feed again after an answer. Kept: Home reads the feed once per burst of answers, shortly after the last one, so the cards stay steady and the row follows.
- "Add an Expert" is a plain link to the Team page. Kept: hiring is on the Team page, and the link says so ("From the Team page").

## Seen while capturing, outside the numbered entries

- The task email greeted the person by the test account's stored name while the app greeted the made-up name. Not a product difference: the capture renamed only the sign-in name; the final capture renames both, so the email and the app say the same name.
- A few shots showed test plumbing a person never types: ids and run markers the scripted model reads, in a message, a task title, a handover and the email. Not a product difference: the final screenshots show the made-up names in their place, and nothing else on the page is changed.
- Right after the onboarding wizard, Home shows Otto's greeting with suggested first tasks, and the prototype's "Your team is ready" card shows once the greeting is done. Kept: onboarding screens are out of scope for this work.
- A card answered in the chat while Home was open stayed on Home, and a click on it seemed to do nothing. Resolved in the final build: the click says "Answered elsewhere" and Home moves on to what came of it; Home also reads the feed again on focus and every minute, and every 15 seconds while someone works, so a result shows soon after it lands.
- With nothing at all on a new account, the message box shows today's onboarding placeholder rather than "What should the team work on?". Kept: the placeholder follows today's rules for new accounts, not a tasks change.
- No email came for a task that went from needing an approval to stuck. Not a product difference, and not the quiet wait the capture first took it for: a task that turns Stuck is never emailed. Otto's email goes only when a task needs the person or has a result, and the email's query (`data/expert_task_email_sql.py`) reads only tasks that are Needs you or Done. The stuck task shows on Home and in the chat.

## Second pass, against the mock (SECRT-4064)

The second pass (SECRT-4058) had its own mock with four tabs: Home, A decision, In chat and First visit. Its last group compared Home with all four sections, a decision card, a result card and the chat's task card with the mock at 1280 and 390 px wide, on a local stack with a journey account and made-up tasks written by hand (Home's feed and the chat's task list served to the page, with later chat messages added the same way). Each group from G15 to G20 had compared its own screens; this pass looked at them together, with the colour rules ("Colour and status marks" in [tasks-and-home.md](tasks-and-home.md)) checked by two new tests.

What matches the mock: the four sections in their order with grey counts, the one-sentence heading, one dark button on the page (the decision's first action), the "For" pill and the parts as rows that open in place, the result's lead, points, file row and quiet next step, In motion's thin bars, Every week's next run at the row's end, the team row's dots (amber for needs you, blue for a new result, a dark pulsing one for working) and "Hire an Expert", the chat card's status mark, steps, leave line and quote, and the chip above the message box. No brand purple, accent or tinted panel anywhere on Home, its sheets or the chat card.

### Fixed in this pass

- **g21-1** A decision card's step held by the person was an amber clock. Fixed in 724f8c15a3: it is the warning dot, read "Waiting on you", as every other needs-you mark.
- **g21-2** The chat card's leave line sat in a grey box with a mail icon and said "It'll be on Home when it's ready.". Fixed in e61a307ead: one plain grey line in the mock's words, "You can leave. It'll be on Home when I need you or when it's done." (the email line is unchanged).
- **g21-3** A stopped task's notice sat in a grey box. Fixed in e61a307ead: its reason, line and button sit straight on the card.
- **g21-4** The chat card's title was body text; the mock draws a 16 px Poppins heading. Fixed in e61a307ead: the h5 heading look.
- **g21-5** A later update's quote sat on the hover grey. Fixed in e61a307ead: the muted paper with its grey rule, as the mock.
- **g21-6** The leave line sat above the steps; the mock closes the card with it. Fixed in b2a0f054f2.

### Kept, with the reason

- A result card keeps a quiet "Open in chat" beside "What I did". The mock has neither: "What I did" is where the request puts the steps, and "Open in chat" is the way to the chat and the file's context.
- In motion says "Step 2 of 5" where the mock says "12 of 20 found". The record holds steps, not counts of items found, and nothing is made up (policy F). The chip above the message box says "2 of 5 done" for the same reason.
- In motion leaves out a task whose decision is on the page (the mock lists the outreach task in both places): it is under Needs you, and one task shows once.
- Every week leaves out "First one arrives this Monday" and the footer "Your team has delivered every week since Nov 17.": no recorded delivery backs them (policy F). "Delivered 3 weeks in a row." shows from two recorded weeks, in digits as every count in a row ("Step 2 of 5"), and in weeks, which holds for any weekly day, where the mock says "three Mondays".
- The first visit's box has no title such as "Monday digest": no stored line carries one (G18).
- "Skip for now" shows only when another decision waits, since a lone card has nowhere to go; the mock shows it on a lone card.
- On a phone the team row scrolls sideways with a fade at its edge (the design pass's fix for a row that hid teammates); the mock wraps it into two rows.
- "4 tasks finished this week" stays under the team row as the way into that list; the mock has no such link.
- The chat card's live line keeps its small dot and medium weight, and the steps stay behind "Max's to-do list: 2 of 5 done" (G19 and G20's decisions); the mock shows plain text and bare steps.
- The quote above a later update reads "You" with a reply icon over the person's words, where the mock labels it with the task's title. The quoted words are the person's own, the card it jumps to carries the title, and its spoken name says where it goes. A product call if the title is wanted.
- The chat has no "Later, in the same chat" divider (G19's list). The capture's chat was Otto's, with a made-up task of Max's served into it, so the face beside each reply and the composer's "Message Max" were not compared.
- "Work that stays inside never asks" (the mock's first decision case) is not built: it changes when the approval check asks and waits on a product call (SECRT-4065).
- Data, not layout: the made-up approvals named each part by its address, where the mock names a person and a studio; the server writes each part's title.

### Verify, on the stack's own data (SECRT-4058)

The verify step took the same screens again on a local stack driven by the scripted model, with model scripts written by hand and nothing served to the page: four Experts hired from the roster ran real turns, so every task, step, file, count, time and team line was the stack's own. It added the first visit, the chat's card once done, and a decision card whose parts open in place (three pieces of sub-work, each with its title and summary).

It fixed three things, each with a test that failed first:

- **Otto's note missing from the Expert's chat**, in a race: a read of the new chat taken before the hand-over row was written made the page follow the turn from that row, and the turn's checkpoint started one row later, so the row showed nowhere. The chat's stream runtime now gives the rows before a turn's checkpoint back to the history (62fd43f109). It is shared code, so this holds with tasks off too.
- **"Not now" alone on a second line** under a long repeat button ("Yes, every Monday at 8:00 AM") in a half-width result card and on a phone. The two buttons now wrap together under the question (bd43a32e61).
- **"changed the team"** in every finishing reply's summary, from the next step's tool. With tasks on it reads "offered a next step" (02e1df1cc8).

Also seen, and kept: a quarterly repeat's button reads "Yes, repeat on a schedule", since the server names hourly, daily, weekly and monthly repeats only (`copilot/tasks/cadence.py`); In motion quotes the step in progress, since a step stores no "-ing" form; a sub-work part's meta line repeats its title; and during the first reply the sidebar reads "Untitled chat" until the chat's title lands.
