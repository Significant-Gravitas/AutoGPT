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
- The first automatic post ends with a line that pings the role in `DISCORD_PING_ROLE_ID`. Edits send the message again without that line.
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

## Setup

Two environments, in the repository's settings:

| Environment | Deployment branches and tags | Holds |
|---|---|---|
| `discord-announcements` | Branch `master` only | Secret `DISCORD_WEBHOOK_URL`, the #announcements webhook. Secret `DISCORD_NOTICE_WEBHOOK_URL`, a webhook in a team channel. Optional variable `DISCORD_PING_ROLE_ID` |
| `discord-announcements-test` | Branch `master` only | Secret `DISCORD_WEBHOOK_URL`, a webhook in a private test server. Secret `DISCORD_NOTICE_WEBHOOK_URL`, a webhook in another channel of that server |

The job's first post creates `discord-announcements-record` (or `discord-announcements-test-record`), with no rules, for its records. Leave those empty.

- **On and off:** the job posts nothing until its environment has `DISCORD_WEBHOOK_URL`, and sends no team notices until it also has `DISCORD_NOTICE_WEBHOOK_URL`. The `check` job runs either way. Add the notice secret first.
- **The notice webhook:** make it in a different channel from the post webhook. The job sends nothing through it otherwise.
- **Existing environments:** if `discord-announcements` or `discord-announcements-test` already exists, check that its only deployment branch is `master` before pasting a secret.
- **The ping:** set `DISCORD_PING_ROLE_ID` in `discord-announcements` to `1143463625097494538`, the Alert role. Each release's first post then pings it.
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

## The webhook secret

- The secrets are available to `master` only.
- After each release, open the `discord-announcements` environment's deployment history. Every entry should be on `master`. If any isn't, rotate both webhooks.
- **To rotate a webhook:** delete it in its channel's Integrations settings, create a new one, and replace its secret. The job can no longer edit posts made with the old post webhook.
- **To stop the job at once:** delete the post webhook. Any server admin can do it. That also stops its team notices.

## What must stay stable

A release runs the workflow file from its own tag, so older tags start the current workflow and script with the names they were tagged with. Keep these unchanged:

- the workflow's file name;
- the branch name `master`;
- the input names `tag`, `target`, `action`, `event` and `release_id`;
- the script's path, and the variables its check mode reads: `ANNOUNCE_MODE=check`, `ANNOUNCE_TAG`, `ANNOUNCE_EVENT`, `ANNOUNCE_ENVIRONMENT` and `GH_TOKEN`. If the job is ever retired, leave a script at that path that exits 0.

New inputs need defaults.

## Settings in the script

- **`ALLOWED_LINKS`:** the link shapes a post may contain. A link survives only if the whole URL matches one of them. Add a shape with a test.
- **`MIN_VERSION`:** the oldest release the job posts.
- **`ALLOWED_PING_ROLE_IDS`:** the roles a post may ping, per environment. Setting the environment variable `DISCORD_PING_ROLE_ID` to one of them makes each release's first post ping that role when it goes out by itself within 24 hours of publishing. Edits and manual runs never ping.

## Reddit

The same highlights are posted to r/AutoGPT by a Devvit app, `.github/community/reddit-releases/`. The app is listed publicly, so any subreddit can install it and get the same posts. It runs on Reddit as its own account, u/autogpt-releases, and reads GitHub's public API every 15 minutes, so nothing in this repository's workflows calls Reddit and no Reddit login is kept in GitHub. Its [README](../../.github/community/reddit-releases/README.md) says what it posts, what moderators set and what modmail hears; this section is for the team.

### The rules are written twice

The Discord script is Python and Devvit runs Node, so the app has its own copy of the rules in `src/render.ts`: which section is copied, headings, links and `ALLOWED_LINKS`, the breaking-change line and the cut at a bullet. Both are tested against the fixtures in `.github/workflows/scripts/fixtures/release_notes/`. **A change to the rules changes both.**

Reddit differs in what Reddit needs:

- `u/name` is broken with a zero-width space, so nobody is pinged.
- A bare `www.` domain is dropped like any link outside `ALLOWED_LINKS`, because Reddit links it.
- A heading's bold line gets a blank line on each side, because Reddit runs lines together otherwise.
- The post is cut at 10,000 characters, and the title is `AutoGPT Platform v0.12.5 is out`, which never quotes the notes.

### What differs from Discord

- The app follows GitHub's 30 newest releases. An edit to an older one needs a sync from the subreddit's moderator menu.
- A release moved back to draft loses its post until it's published again. On Discord the post stays.
- There is no ping.
- Its notes go to the modmail of each subreddit that installs it, not a team channel. Notes with no Highlights section are flagged by the Discord job, and adding the section fixes both.
- The default footer's agpt.co link is tagged `utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-<subreddit>`, with the installing subreddit's name in lowercase, such as `r-autogpt`.

### Shipping

Reddit offers no credential for CI, so the app ships by hand from the team's desktop, signed in to Devvit as u/AutoGPT_Official. `npx devvit login` keeps that account's whole Reddit login in `~/.devvit/token`. Treat it like the account's password: keep it on that machine, and run `npx devvit logout` when you're done.

A code change goes through a pull request, CI (`.github/workflows/community-reddit-releases-ci.yml`, which type-checks, tests and builds it with no secret) and a merge to `dev`. Then, from a clean checkout of that commit, in the app's folder:

1. `pnpm install`, then `npx devvit upload`. That makes a private build and installs it in the private test subreddit.
2. Check it there (below), then `npx devvit publish --public`. Reddit reviews every version, usually in 1–2 business days for an update.
3. An approved version doesn't install itself: press Update for r/AutoGPT in the app's page on developers.reddit.com.

A settings change needs no upload: a moderator edits the app's settings on Reddit.

### Testing

In the private test subreddit the app can read a public scratch repository with fake `autogpt-platform-v9.9.x` releases. Two developer settings switch that on:

```sh
npx devvit settings set testSubreddit    # the test subreddit's name
npx devvit settings set testRepository   # owner/name of the scratch repository
```

There the app reads that repository and posts without the moderators' switch. Everywhere else the two settings change nothing.

`npx devvit logs <subreddit>` streams the app's log: one JSON line per decision, such as `posted`, `edited`, `gone`, `noted` and `github_refused`. Each read of GitHub logs the running count of reads and refusals.

### Turning it off

Moderators turn off "Post releases automatically" in the app's settings. Uninstalling also stops it, but deletes its records.
