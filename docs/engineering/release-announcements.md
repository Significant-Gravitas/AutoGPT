# Release announcements in Discord and on Reddit

Each platform release's highlights are posted to #announcements in the public AutoGPT Discord, and that one message follows the release:

- Publishing a release posts it.
- Editing the notes edits the post.
- Deleting the release removes the post. When a new release has already taken the same tag, that holds only for tags whose relay sends `release_id` (see How it runs).

Nobody approves each post. A person writes the release notes, and the post copies their `## ✨ Highlights` section.

## What release notes need

A level-2 heading with "Highlights" in it, such as `## ✨ Highlights`, with the highlights under it, written for users. The post copies that section up to the next level-2 heading or `---`.

- **Without it, the release isn't announced.** Not every release needs highlights, so leaving the section out is fine when there's nothing worth announcing. The release's own workflow run then fails on "Release notes have a Highlights section", and a line goes to a team channel, so a section that was forgotten gets noticed.
- **Add the section within 24 hours of publishing** and the post goes out by itself. The 24 hours are counted when the `post` job runs, usually a minute or two after the edit, so an edit made right at the end can miss them. Then run a `sync` by hand (below).
- **After 24 hours,** add the section, then run a `sync` by hand (below).
- **Removing the section** from a posted release cuts its post down to the headline and link. Putting it back restores the post.
- **A prerelease** is announced when it's promoted to a full release. Promotion keeps the time it was first published, so one promoted more than 24 hours after that needs a `sync` by hand.
- **Keep the section under about 1,700 characters** to have all of it in the post. A Discord message holds 2,000, and the heading, the link and the ping take the rest. Past that, whole bullets are left out from the end, and the link at the bottom reads "More in the full release notes".

GitHub emails you about the failed run only if your notification settings include failed workflow runs: on github.com, open Settings, then Notifications, then Actions under System.

## What the post looks like

One plain Discord message, in Markdown:

```
## AutoGPT Platform v0.12.1 is out
- **First highlight.** Its text.
- **Second highlight.** Its text.

[Full release notes](https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.1)
```

- The highlights are copied as written. Headings inside the section become bold lines. Images, HTML and code fences are dropped, and links are kept only when they point at the places listed in `ALLOWED_LINKS`.
- When the notes have a level-2 or level-3 heading with "Breaking" in it, the line "**Self-hosting?** This release has a breaking change. See the notes." goes above the link.
- The first automatic post ends with a line that pings the role in `DISCORD_PING_ROLE_ID`, at most about once a week (see [The weekly ping cap](#the-weekly-ping-cap)). Edits send the message again without that line.
- Link previews are off, so links show as links and no preview cards appear under the post.

The code:

- Workflow: `.github/workflows/platform-release-announce.yml`.
- Script: `.github/workflows/scripts/release_discord_post.py`, which uses Python's standard library only.
- Tests: `.github/workflows/scripts/test_release_discord_post.py`.

## How it runs

- **`relay`** runs on each release event for an `autogpt-platform-*` tag. It holds no secret. It dispatches the same workflow on `master` with the tag and the event. When the tag's own copy of the relay sends `release_id`, it passes the release's id too; older tags' relays don't send it.
  - With the id, a `deleted` or `unpublished` run finds the post by it and removes only that release's post, even when a new release has taken the tag. The new release is posted by its own events.
  - Without it, the run reads the release at the tag. If a new release has already taken the tag, the run doesn't find the old post.
- **`check`** runs on a release's `released` and `edited` events, in the release's own run. It holds no secret and only reads. It checks the release notes and fails when they need a person, such as notes with no Highlights section. A passing check says nothing about the Discord post itself: the `post` run's summary says what happened there.
- **`post`** runs on `master` only. It reads the release fresh from GitHub, renders the message, and posts, edits or removes it through the channel's webhook. Runs for the same release and target go one at a time; the others wait their turn.

The `post` job keeps a record of which Discord message belongs to which release as a GitHub deployment on the release's tag, in the `discord-announcements-record` environment. Each record's "View deployment" link on the repository's Deployments page opens its post.

## Team notices

When a release needs a person, the `post` job also posts one line in a team channel, through a second webhook. Each line says what to do:

- **Not announced yet:** the notes have no usable Highlights section. Fix it within 24 hours of publishing and the post goes out by itself.
- **Has highlights but isn't announced:** it was published over 24 hours ago. Run a `sync` by hand.
- **Cut to its headline:** the Highlights section was removed from a posted release. Put it back.
- **Needs a person:** the post run failed. The line links the run.

The same line isn't sent twice in a row for one release, as long as the job can record which line it sent. If that record can't be written, the next run may send the line again. Manual runs send none. The job keeps which line it sent last as a GitHub deployment in the same record environment.

#announcements is an Announcement channel. The job doesn't send its posts on to servers that follow the channel. Pressing Publish on a post does, and the job's later edits then change those copies too.

## The weekly ping cap

A release post pings the role in `DISCORD_PING_ROLE_ID` by itself at most once every 6 days, counted from the job's last ping. Releases can ship several times a day, and a ping for each would be too many.

- **Between pings, a release's first post is held** for up to an hour, when holds are on (`DISCORD_OFFER_WEBHOOK_URL` is set). That is once the last ping is more than 24 hours old. A line in a team channel says the release is waiting to be announced, and when it will post. React to it with 🔔 to post it now with the ping, or with 🔕 to post it now without. Deleting the line also posts it now, without the ping. With no answer, it posts without the ping when the hour is up. The job checks the line every 30 seconds and acts on a reaction once it's there on two checks in a row. When the hold ends, the line is changed to say what happened.
- **Within 24 hours of any ping** a release posts at once, without the ping, and nothing goes to the team. The run summary says why.
- **A release is held once.** If its post fails after the hold, a later run posts it without the ping.
- **A newer release ends an older one's hold:** the older one posts at once, without the ping, and then the newer one is held.
- **Each ping is recorded** as a GitHub deployment with the task `discord-release-ping`, and each hold with the task `discord-release-hold`, in the same record environment. The cap reads the ping records, and one the job couldn't finish writing counts as a ping. A ping still counts after its release is deleted.
- **A ping also posts the release to r/AutoGPT,** once the Reddit app's posting is on there: by default the app posts the releases this job pinged for (see [Which releases post by themselves](#which-releases-post-by-themselves)). So a 🔔 on a hold line also puts the release on r/AutoGPT, where it takes the highlight and is crossposted to the other subreddits that use the app.
- **When the ping records can't be read** before a first post, the release isn't posted and the run fails. The release's next run posts it; a `sync` by hand posts it without the ping. When they can't be read again just after the job reserves the ping, the release is posted at once without it; the run summary says which happened.
- **While a release is held, its other runs wait their turn:** an edit's, a delete's, a `sync` or a `remove`. Each then acts on the release as it is by then, and an edit made during the hold is in the post.
- **A held run that stops** (cancelled, timed out, or its runner lost) is picked up by the release's next run, which goes on reading the same line until the hour is up. "Re-run failed jobs" does the same. A `sync` by hand posts a stopped hold at once, without the ping, and changes its line to say so. If no run comes, the next release's run tells the team that the release may not be announced, and which sync to run.
- **To stop the ping for a held release,** clear `DISCORD_PING_ROLE_ID`, then delete the line (the release posts at once, without the ping) or cancel the run. A run that is already holding keeps the role it started with; the run that picks up a cancelled hold reads the variable again.
- **To stop a held announcement,** move the release back to draft, delete it, or take out its Highlights section. Then react 🔕 or delete the line. The job reads the release again when the hold ends and posts nothing. A `remove` doesn't stop a hold: the release posts first, and the `remove` takes it down when its turn comes. Cancelling the run doesn't stop it either: the release's next run picks the hold up.
- **To keep a pinged release off r/AutoGPT,** do the same: move it back to draft, delete it, or take out its Highlights section. A `remove`, or deleting the Discord post, doesn't stop it, and the app's **Remove a release post** works only once the post is up. A pause, or posting turned off, only delays it: turned back on within about a day of the release and of the ping, the release posts.
- Manual runs never ping and are never held.

## Setup

Two environments, in the repository's settings:

| Environment | Deployment branches and tags | Holds |
|---|---|---|
| `discord-announcements` | Branch `master` only | Secret `DISCORD_WEBHOOK_URL`, the #announcements webhook. Secret `DISCORD_NOTICE_WEBHOOK_URL`, a webhook in a team channel. Optional secret `DISCORD_OFFER_WEBHOOK_URL`, which turns on holds. Optional variable `DISCORD_PING_ROLE_ID` |
| `discord-announcements-test` | Branch `master` only | Secret `DISCORD_WEBHOOK_URL`, a webhook in a private test server. Secret `DISCORD_NOTICE_WEBHOOK_URL`, a webhook in another channel of that server |

The job's first post creates `discord-announcements-record` (or `discord-announcements-test-record`), with no rules, for its records. Leave those empty.

- **On and off:** the job posts nothing until its environment has `DISCORD_WEBHOOK_URL`, and sends no team notices until it also has `DISCORD_NOTICE_WEBHOOK_URL`. The `check` job runs either way. Add the notice secret first.
- **The notice webhook:** make it in a different channel from the post webhook. The job sends nothing through it otherwise.
- **Existing environments:** if `discord-announcements` or `discord-announcements-test` already exists, check that its only deployment branch is `master` before pasting a secret.
- **The ping:** set `DISCORD_PING_ROLE_ID` in `discord-announcements` to `1143463625097494538`, the Alert role. A release's first post then pings it, at most about once a week.
- **The hold webhook (optional):** the hold lines go through `DISCORD_OFFER_WEBHOOK_URL`, and there are no holds without it: a release between pings is then posted at once, without the ping. Use a webhook made for this; it can sit in the notice channel. Make it in a channel where only the people who may ask for a ping can add reactions. It must be in a different server from the post webhook, or the job holds nothing and the run fails. Replacing it while a release is held posts that release without the ping.
- **Before the first hold:** check which channel the hold lines will go to, that it is in a different server from #announcements, and who can add reactions there.
- **The webhook:** create it in the channel's settings, under Integrations, then Webhooks. Name it "AutoGPT" and give it the server's icon. Paste its URL straight into the secret field and nowhere else.
- **Mention permission:** in #announcements, deny @everyone the "Mention @everyone, @here and All Roles" permission.
- **Who can copy the webhook URL:** anyone with Manage Webhooks on the channel. Keep that list short.

## Sync or remove a post by hand

Run the workflow from the Actions tab on `master`:

- **`tag`:** the release tag, such as `autogpt-platform-beta-v0.12.2`.
- **`target`:** `test` for the test server, `production` for #announcements.
- **`action`:** `sync` posts the release's message, or brings it in line with the notes. `remove` deletes it.
- **`event`:** leave it as `manual`.

A `sync` of a release with no Highlights section fails and says so. Releases older than `MIN_VERSION` are never posted. A post made by hand doesn't ping.

## When something goes wrong

- **"Release notes have a Highlights section" failed:** its message says what to do. Usually that's adding a `## ✨ Highlights` section to the notes. Within 24 hours of publishing, that's all; after that, also run a `sync`.
- **"Post state unknown":** look in #announcements. If a post for that release is there, delete it, then run a `sync`.
- **A post a moderator deleted** stays deleted until someone runs a `sync`.
- **A release moved back to draft** starts no run, so its post stays. Run a `remove` for its tag.
- **A release deleted together with its tag** may not start the workflow. Run a `remove` for that tag. Its record is still found after the release and the tag are both gone.
- **A team line says a release "may not be announced":** its hold stopped and no run picked it up. Run a `sync` for its tag; it posts without the ping.
- **A hold line says the announcement needs a person:** the post failed after the hold. The line links the run. A later run posts the release without the ping.

## The webhook secret

- The secrets are available to `master` only.
- After each release, open the `discord-announcements` environment's deployment history. Every entry should be on `master`. If any isn't, rotate both webhooks.
- **To rotate a webhook:** delete it in its channel's Integrations settings, create a new one, and replace its secret. The job can no longer edit posts made with the old post webhook. Before a routine rotation of the hold webhook, end each hold: if its run is still going, delete its line (the release then posts without the ping) and wait for the run to finish; if its run already stopped, run a `sync` for its tag, which posts it without the ping and marks its line. If the webhook may be exposed, rotate it at once; then wait for any held run to finish, check that each release held at the time was announced, and delete its old line in the team channel by hand, since the new webhook can't change it.
- **To stop the job at once:** delete the post webhook. Any server admin can do it. That also stops its team notices.

## What must stay stable

A release runs the workflow file from its own tag, so older tags start the current workflow and script with the names they were tagged with. Keep these unchanged:

- the workflow's file name;
- the branch name `master`;
- the input names `tag`, `target`, `action`, `event` and `release_id`;
- the script's path, and the variables its check mode reads: `ANNOUNCE_MODE=check`, `ANNOUNCE_TAG`, `ANNOUNCE_EVENT`, `ANNOUNCE_ENVIRONMENT` and `GH_TOKEN`. If the job is ever retired, leave a script at that path that exits 0.
- the ping records' shape, which the Reddit app reads (see [Which releases post by themselves](#which-releases-post-by-themselves)): the environment `discord-announcements-record`, the task `discord-release-ping`, the release's tag as `ref` and its id as `payload.release_id`, `v1 pinged <message id>` and `v1 unpinged` as the statuses' descriptions, of which the newest in a known form decides, and `github-actions[bot]`, the workflow's own token, as the maker of each record and status.
- the run that makes a ping record also writes its status, in a `post` job limited to under 2 hours (90 minutes now): the Reddit app stops reading a record that still has no known status 2 hours after it was made (see [Which releases post by themselves](#which-releases-post-by-themselves)).
- a ping at most about 25 hours after its release: a hold begins only while the release is within `FRESH_WINDOW` (24 hours), and a held release's ping goes out only within `HOLD_WINDOW` (1 hour) of its hold line. The Reddit app counts only ping records made within 26 hours of the release, so raising either constant means raising the app's window too (see [Which releases post by themselves](#which-releases-post-by-themselves)).

New inputs need defaults.

## Settings in the script

- **`ALLOWED_LINKS`:** the link shapes a post may contain. A link survives only if the whole URL matches one of them. Add a shape with a test.
- **`MIN_VERSION`:** the oldest release the job posts.
- **`ALLOWED_PING_ROLE_IDS`:** the roles a post may ping, per environment. Setting the environment variable `DISCORD_PING_ROLE_ID` to one of them makes a release's first post ping that role when it goes out by itself within 24 hours of publishing, within the weekly cap. Edits and manual runs never ping.
- **`PING_GAP`, `PING_FLOOR`:** the cap's 6 days, and the 24 hours after a ping with no ping and no hold.
- **`HOLD_WINDOW`, `HOLD_POLL`:** how long a held release waits, an hour, and how often the job checks its line, every 30 seconds.
- **`HOLD_MIN_REACTIONS`, `HOLD_CONFIRM_READS`:** how many 🔔 a line needs, and on how many checks in a row.
- **`HOLD_HANDOVER`, `HOLD_GONE_RECHECK`, `HOLD_STALE_AFTER`:** how long a newer release waits for the older holds it ended to close, how soon a line read as deleted is checked again, and how long past its hour a stopped hold is left before the next release's run tells the team.

## Reddit

The same highlights go to Reddit through a Devvit app, `autogpt-official-bot`, whose code is in `.github/community/reddit-app/`. It posts as its own account, u/autogpt-official-bot.

- **r/AutoGPT is the home.** Its install reads GitHub's public API every 15 minutes and writes the release posts.
- **Other subreddits get crossposts.** The app is listed publicly, so any subreddit can install it. Those installs crosspost r/AutoGPT's posts and never read GitHub.

Nothing in this repository's workflows calls Reddit, and no Reddit login is kept in GitHub. The app's [README](../../.github/community/reddit-app/README.md) says what it posts, what moderators set and what modmail hears; this section is for the team.

### The rules are written twice

The Discord script is Python and Devvit runs Node, so the app has its own copy of the rules in `src/releases/render.ts`: which section is copied, headings, links and `ALLOWED_LINKS`, the breaking-change line and the cut at a bullet. Both are tested against the fixtures in `.github/workflows/scripts/fixtures/release_notes/`. **A change to the rules changes both.**

Reddit differs in what Reddit needs:

- `u/name` is broken with a zero-width space, so nobody is pinged.
- A bare `www.` domain is dropped like any link outside `ALLOWED_LINKS`, because Reddit links it.
- A heading's bold line gets a blank line on each side, because Reddit runs lines together otherwise.
- Reference links' definitions are dropped, and a reference link keeps only its text, because Reddit links them. A reference left in the output drops the whole highlights text.
- The post is cut at 10,000 characters, and the title is `AutoGPT Platform v0.12.5 is out`, which never quotes the notes.

### What differs from Discord

- The app follows GitHub's 30 newest releases. An edit to an older one needs a sync from the subreddit's moderator menu.
- A release moved back to draft loses its post until it's published again. On Discord the post stays.
- There is no ping, and every post lands in members' feeds. So by default r/AutoGPT gets by itself only the releases this job pinged for (below).
- Its notes go to the subreddit's modmail, not a team channel. Notes with no Highlights section are flagged by the Discord job, and adding the section fixes both.
- When GitHub doesn't answer, nobody is told. The app waits until the time GitHub gives. A release this job pinged for is looked for on its next due run after that: each run in its first 2 hours, then the run at :07, until it's 29 hours old. Once its ping is found, it posts while the ping is under 24 hours old and the release under 48, one release a day at most. With every release posting, a release published while reads fail still posts by itself on the first read that works, up to 7 days after it came out; a pause, or posting turned off, isn't a failure, so a release that comes out then waits for a sync once it's over 24 hours old.
- **The app never approves its own posts.** Devvit's rules forbid an app to get round Reddit's or Devvit's enforcement, including any against the app itself. A post or crosspost that AutoModerator or Reddit's filters hold waits for a moderator, and modmail hears once. By itself, the app puts back only a post it took down; a sync also puts back another moderator's removal. Neither puts back one by Reddit.
- Other subreddits find r/AutoGPT's post among the app account's 100 newest posts, and each crosspost is one of them. At around 100 crossposting subreddits, r/AutoGPT's post can fall out of that window before every install has crossposted it.
- The footer's agpt.co link is tagged `utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-autogpt`.

### Which releases post by themselves

r/AutoGPT's moderators choose in the setting "Which releases post by themselves": the releases this job pinged for, the default, or every release with highlights published in the last 24 hours. **Sync a release post** posts any release either way.

By default a release posts by itself at the app's next run after one of its ping records says the ping went out:

- A record counts when `github-actions[bot]` made it in `discord-announcements-record` with the task `discord-release-ping`, its `ref` is the release's tag, its `payload.release_id` is the release's id, and it was made within 26 hours after the release was published.
- Its newest status in a known form decides, among the statuses `github-actions[bot]` made, newest by the highest id: `v1 pinged <message id>` posts the release, and `v1 unpinged` doesn't. Any other text is passed over.
- The record must be under 24 hours old, and the release published in the last 48 hours. There is no 7-day catch-up.
- The app posts at most one release by itself a day. When two are due, the older posts, and the other posts once the day is over if its record is still under 24 hours old.

For a release with highlights and no post, a run reads the ping records on the release's tag: on every run for the first 2 hours after it was published, then on the run at :07, until 29 hours after it, so a record made at the end of its 26 hours is read. The newest release is read first, then the statuses of its records, newest first, and a run makes 4 of these reads at most, after its edits and take-downs. A run that runs out of reads keeps a tag for the next run with reads due to start after: the release it stopped at, or the one before it when none of that release's statuses was read. A run that finishes them clears it, unless it passed over a waiting release that wasn't due. The app keeps each record's known status, with its id and time, until the release posts, and reads again only records with none. A record that still has no known status 2 hours after it was made is kept as having none, and isn't read again. A read that fails is never taken as no ping: the release waits for a later run.

Modmail hears once when a release this job pinged for couldn't go up in time. It also hears once when the app can't tell: more than 5 records for one release, a full page of records on its tag, or a record with no status in a known form 30 minutes after it was made, with none of the release's records left unread.

### Who owns it

What Devvit allows:

| Question | Answer |
| --- | --- |
| Can an app have several developers? | No. Only the app's one owner can upload or publish it |
| Can its owner change? | Not in anything Reddit documents |
| Who changes its developer settings and its secret? | The owner, from the CLI |
| Who installs, updates and sets it up in a subreddit? | That subreddit's moderators |
| Who sees review results? | The owner: by email, and on developers.reddit.com |

So the app belongs to the Reddit account u/AutoGPT_Official. The team shares that account through the team's password manager, which holds its password, two-factor seed and recovery codes. Losing the account would orphan the app and its name.

| Task | Who | With |
| --- | --- | --- |
| Change the code | Anyone with the repository | A pull request, CI and a merge to `dev` |
| Upload, test, publish, withdraw | Anyone on the team | `npx devvit login` as u/AutoGPT_Official on their own machine, the steps below, then `npx devvit logout` |
| Pause the app everywhere | Anyone on the team | The `paused` developer setting |
| Read Reddit's review mail | Anyone on the team | The account's inbox |
| On r/AutoGPT: install, update, settings, sync, remove | A moderator of r/AutoGPT | Reddit, signed in |
| In another subreddit | Its own moderators | Nothing from us |

Once u/AutoGPT_Official is a moderator of r/AutoGPT with full permissions, anyone on the team can do the r/AutoGPT row too.

Reddit offers no credential for CI, so none of this runs in Actions. `npx devvit login` keeps the account's whole Reddit login, with every scope, in `~/.devvit/token`: it can post as u/AutoGPT_Official. Treat it like the account's password, never put it in GitHub, and run `npx devvit logout` when you're done.

### The first time

Run these in `.github/community/reddit-app/`, signed in to Reddit as u/AutoGPT_Official in your browser.

1. `pnpm install`, then `npx devvit login`.
2. Create the app on Reddit from a throwaway copy. `devvit init`, and `devvit upload` of an app Reddit doesn't know yet, run `git init` and `npm install` and rewrite `package.json` in the folder they run in. So copy two files to an empty folder outside the repository and run `init --force` there. Without `--force`, `init` finds the name in `devvit.json`, says the app is already initialized and stops.

   ```sh
   mkdir /tmp/devvit-init && cp devvit.json package.json /tmp/devvit-init && cd /tmp/devvit-init
   npx --yes devvit@0.15.7 init --force   # the devvit version in package.json
   ```

   The browser page it opens names the app. Keep `autogpt-official-bot`: the name is permanent, and it is the account that posts. If Reddit says it's taken, stop and ask the team before picking another. If Reddit asks you to accept its developer terms, accept them; the CLI's own link for that is developers.reddit.com/create-account. Then delete the copy.
3. Back in the app's folder, `npx devvit upload`. That makes a private build, installs it in a private test subreddit whose name it prints, and sends `api.github.com` to Reddit's domain review, which usually takes 1–2 business days. The first upload writes the subreddit into `devvit.json` as `dev.subreddit`; keep that out of commits.
4. Test it (see Testing).
5. In the [app's developer settings](https://developers.reddit.com/apps/autogpt-official-bot/developer-settings), paste the links to the Terms and Privacy pages. Reddit won't publish an app that uses fetch without them.
   - `https://github.com/Significant-Gravitas/AutoGPT/blob/dev/.github/community/reddit-app/TERMS.md`
   - `https://github.com/Significant-Gravitas/AutoGPT/blob/dev/.github/community/reddit-app/PRIVACY.md`
6. Publish it (see Publishing a version). Reddit's first review takes about a week, longer for an app that uses fetch, and pauses over some holidays.
7. A moderator of r/AutoGPT installs it from its page on developers.reddit.com, with posting off, and sets "Highlight each release post for this many days" to 14. They run **Sync a release post** for the newest release that has no Reddit post, or wait for the next release, and turn posting on once that post reads right. If the filters hold that post, modmail says so, and the moderator approves it in the mod queue.
8. Watch the first crosspost. A private subreddit's posts can't be crossposted, so crossposts can't be tried before approval. Before any other subreddit hears of the app, sign in as u/AutoGPT_Official, make a small public subreddit, install the app there and turn posting on. The next release's crosspost shows up there within 15 minutes of r/AutoGPT's post.

### Publishing a version

A code change goes through a pull request, CI (`.github/workflows/community-reddit-app-ci.yml`, which type-checks, tests and builds it with no secret) and a merge to `dev`. Then, from a clean checkout of that commit:

```sh
pnpm install --frozen-lockfile
npx devvit upload                    # check it in the test subreddit first
npx devvit publish --public          # prints the new version, such as 0.0.2
git tag reddit-app-v0.0.2            # the version it printed, on this commit
git push origin reddit-app-v0.0.2
```

- Every published version gets a tag, so the code a subreddit runs can always be found.
- Reddit reviews every version, usually in 1–2 business days for an update.
- An approved version doesn't install itself. Each subreddit's moderators press Update, r/AutoGPT's included, and older versions keep running until they do.
- Version numbers only go up. `publish` takes the next patch number unless it's given `--version`.

A settings change needs no upload: a moderator edits the app's settings on Reddit.

### Order of shipping

Reddit reviews each version whole; there is no review per feature. So:

- **Release posts ship first, alone.** Version 1 is release posts only, and goes live on r/AutoGPT before another feature is added.
- **A later feature merges to `dev` only when its version is ready to send,** so `dev` can always be published.
- **A subreddit keeps the version it installed** until a moderator presses Update. A version waiting in review, or refused, changes nothing there.
- **A release-post fix can jump the queue.** When release posts need a fix while a newer version waits in review:
  1. `npx devvit publish --withdraw` pulls the waiting request.
  2. Make the fix on a branch from the tag of the version that's live. Publish it from there with a number above the withdrawn version's, `npx devvit publish --public --version <number>`, and tag it.
  3. Merge the fix to `dev`, then publish the withdrawn work again on top of it, with a higher number still.

### What must stay stable

Every version Reddit approved may still be running somewhere, because each subreddit updates by hand. Keep these unchanged:

- the release post's title, `AutoGPT Platform v<version> is out`: other subreddits' installs find r/AutoGPT's post by it;
- the home subreddit, r/AutoGPT (`HOME_SUBREDDIT` in `src/config.ts`);
- the developer settings' names and meanings: `paused`, `githubToken`, `testSubreddit` and `testRepository`;
- what older versions wrote to Redis. A new version must still read it, and converts it when it's installed over an older one.

### Testing

`Significant-Gravitas/reddit-releases-test` is a public repository that holds test releases only, tagged like `autogpt-platform-v9.9.1`. Make them there when a test needs them. Two developer settings put the test subreddit in test mode:

```sh
npx devvit settings set testSubreddit    # asks for the test subreddit's name
npx devvit settings set testRepository   # asks for Significant-Gravitas/reddit-releases-test
```

In that subreddit the app acts as r/AutoGPT: it reads that repository, and posts without the moderators' switch. Everywhere else the two settings change nothing. Setting `testRepository` to `off` ends test mode.

It also reads that repository's ping records, in `discord-announcements-record` as in AutoGPT's, and never `discord-announcements-test-record`, where this job's test runs write. A test ping is a ping record there, written as this job writes one.

`npx devvit logs <subreddit>` streams the app's log: one JSON line per decision, such as `posted`, `edited`, `gone`, `crossposted`, `noted` and `github_refused`. Each read of GitHub logs the running count of reads and refusals.

Crossposts, a post removed by hand and a reinstall are covered by the unit tests only.

### Pausing it

Anyone on the team can stop the app in every subreddit, without being a moderator anywhere:

```sh
npx devvit settings set paused   # answer on to pause it; any other answer lets it run
```

While it's paused, the schedule, **Check releases now** and **Sync a release post** do nothing, and **Remove a release post** still works. A subreddit's moderators can also turn off "Post releases automatically" there. Uninstalling stops it too, but deletes its records.

### If GitHub limits reads

Only r/AutoGPT's install reads GitHub, 4 times an hour, with no token. A release with highlights that waits for its ping adds up to 4 reads a run: on every run for its first 2 hours, then hourly until 29 hours after it came out, about 35 in all when no ping comes. If the log shows `github_refused` for more than about one read in twenty over a week, or a refusal ever keeps a pinged release off Reddit past its day, make a fine-grained token under a team GitHub account, with read-only access to public repositories and nothing else, and give it to the app as its one secret:

```sh
npx devvit settings set githubToken
```

A token GitHub rejects is dropped, and the read is made without it.
