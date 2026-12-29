# AutoGPT release posts

A Reddit app that shares new releases of the AutoGPT Platform. When AutoGPT's Discord announcement pings for a release whose notes on GitHub have a "Highlights" section, the app posts those highlights in r/AutoGPT and keeps the post in step with the notes. Any other subreddit that installs the app gets a crosspost of that post.

It posts as its own account, u/autogpt-official-bot, and posts nothing until a moderator turns it on. Moderators can sync or remove any release post from the subreddit's moderator menu. The AutoGPT team runs it, and it stores nothing about any redditor.

## What it does

**In r/AutoGPT**, the app writes the release posts:

- **Posts each release once.** A release is posted when its notes have a `## ✨ Highlights` section. The post copies that section.
- **About one release a week posts by itself.** A release posts by itself when AutoGPT's Discord announcement pinged for it: within about 15 minutes of a ping in the release's first 2 hours, and within about an hour of a later one. The app looks for the ping until 29 hours after the release. The post has a day from the ping, and two days from the release, to go up. The app posts at most one release by itself a day. Any other release waits for a moderator to run **Sync a release post**.
- **Or every new release, if you choose.** With "Which releases post by themselves" set to every release with highlights, a release published in the last 24 hours posts within about 15 minutes.
- **Keeps the post in step.** Editing the release notes edits the post. If the Highlights section is taken out, the post is cut down to its links; putting it back restores it.
- **Takes the post down when the release goes.** If the release is deleted on GitHub, or moved back to a draft, the app removes its post as a moderator, which can be undone. Publishing the release again under the same tag brings the same post back.
- **Never posts** prereleases, drafts, or anything that isn't an AutoGPT Platform release.

**In any other subreddit**, the app shares r/AutoGPT's posts:

- **Crossposts each release post.** Every 15 minutes it looks through its own recent posts in r/AutoGPT, and crossposts each release post that is under 24 hours old and isn't removed. It never reads GitHub.
- **Follows r/AutoGPT's post.** A crosspost shows the original, so edits to the notes show up by themselves. For 14 days, if r/AutoGPT's post is removed the crosspost comes down too, and it goes back up when that post returns. A crosspost your moderators removed stays removed.
- **Gets nothing** while r/AutoGPT's post is missing or removed.

**Everywhere,** the app tells the moderators in modmail when a release post needs a person (see below).

## The post

- **Title:** `AutoGPT Platform v0.12.5 is out`. Reddit titles can't be edited, so the title never quotes the notes.
- **Body:** the Highlights section as written, then a link to the full release notes, a footer, and a line saying the post was made automatically from the release notes. Headings become bold lines. Images and HTML are left out, code fences are removed and their contents shown as plain text, and only links to AutoGPT's own pages are kept; a reference-style link keeps only its text. Usernames written as u/name are broken so nobody is pinged. When the notes mention a breaking change, a line tells people who self-host to read the notes.
- **Length:** a post over 10,000 characters loses whole bullets from the end, and its link reads "More in the full release notes".
- **Flair:** a post or crosspost gets the post flair named in the settings, `Release` by default. The app looks it up by its text and never creates flair. If the subreddit has no such flair, the post goes up without one and modmail hears once. If the subreddit has a `Bot` user flair, the app's account wears it.
- **Community highlight:** off unless the moderators set a number of days. Then each new post or crosspost is highlighted with the Announcement label, in place of the app's last one. A subreddit holds six highlights, and a seventh pushes one out, so the app takes off its own last highlight first and then counts: if six are still up, it adds none and modmail hears once. It never touches a highlight it didn't make, and never puts back one that a person or Reddit took off. Only the newest release's post is highlighted, so a sync of an older release leaves the highlight where it is.
- **Approval:** the app never approves its own posts. If AutoModerator or Reddit's filters hold a post or crosspost, it waits in the mod queue for a moderator, modmail hears once, and the app highlights it once it's approved.

## Settings

Moderators change these in the app's settings for their subreddit.

| Setting | Default | What it does |
| --- | --- | --- |
| Post releases automatically | Off | Off: the app posts nothing by itself, and installing it posts nothing. Outside r/AutoGPT, on means crossposts. |
| Highlight each release post for this many days | 0 | 0 turns highlighting off. r/AutoGPT uses 14. |
| Release post flair | `Release` | The text of an existing post flair. |
| Release post footer, used in r/AutoGPT only | "Try it on agpt.co, or self-host from GitHub", with links | Markdown, shown below the release notes link. A footer too long for a post of 10,000 characters is left out. Other subreddits' crossposts show r/AutoGPT's post, footer and all. |
| Which releases post by themselves, used in r/AutoGPT only | Those AutoGPT's Discord announcement pinged for | The other choice is every release with highlights, published in the last 24 hours. Sync a release post works either way. |

The footer's link to agpt.co is tagged `utm_content=r-autogpt`, so AutoGPT can count visits from Reddit. It names the subreddit, not anyone in it.

**Updates are yours to press.** A new version of the app never installs itself. When one is out, a moderator presses Update on the app's page in the App Directory. Until then the version you installed keeps working.

**To stop the app at once,** turn off "Post releases automatically". Once it's back on, a ping the app has found, or finds while the release is under 29 hours old, still posts its release while the ping is under 24 hours old and the release under 48, one release a day at most. With every release posting, a release published in the last 24 hours posts. Any other release takes a sync. Uninstalling also stops the app, but deletes its records.

## Moderator menu

In the subreddit's moderator menu. The app checks that the person using them is a moderator who can manage posts.

- **Sync a release post:** takes a release tag, such as `autogpt-platform-beta-v0.12.5`. In r/AutoGPT it posts that release, or brings its post back and in line with the notes. Elsewhere it crossposts r/AutoGPT's post for that release, or puts the crosspost back. It has no 24-hour limit. It puts back only a post a moderator removed, never one Reddit removed or its filters hold.
- **Remove a release post:** takes a tag and removes that release's post or crosspost. It stays removed, whatever happens to the release, until a sync.
- **Check releases now:** runs the 15-minute check straight away.

## When something goes wrong

The app sends a note to the subreddit's modmail, once per release and cause, or once in all where the table says so.

| What happened | What the app does | The note says |
| --- | --- | --- |
| GitHub doesn't answer | Waits until the time GitHub gives, or 15 minutes, and tries again. A release Discord pinged for is looked for on its next due run after that: each run in its first 2 hours, then the run at :07, until it's 29 hours old. Once its ping is found, it posts while the ping is under 24 hours old and the release under 48, one release a day at most. With every release posting, a release published while reads fail posts on the first read that works, up to 7 days after it came out | Nothing: the app catches up by itself |
| AutoModerator or Reddit's filters hold a new post or crosspost | Leaves it for a moderator to approve, and highlights it once approved | That it's waiting for approval |
| A moderator or Reddit removes a release post in r/AutoGPT | Leaves it removed | Which post. A sync puts back a moderator's removal, never Reddit's |
| Posting fails, or the app can't tell whether it posted | Stops for that release | Check the subreddit, then sync |
| A release Discord pinged for couldn't go up within a day of the ping and two days of the release | Nothing | Run a sync to post it |
| The app can't tell from GitHub whether Discord's announcement pinged for a release | Doesn't post it by itself | Run a sync if it should be on Reddit |
| With every release posting, a release gets highlights after its first 24 hours | Nothing | Run a sync to post it |
| The subreddit has no post flair with the setting's text | Posts without flair | Sent once in all |
| Six highlights are already up | Adds no highlight | Sent once in all |
| Reddit refuses a crosspost, as in a subreddit that doesn't allow them | Tries again while r/AutoGPT's post is under 24 hours old | Sent once in all |
| The post flair, the Bot flair or the highlight can't be set | Keeps the post | What to set by hand |

## Fetch Domains

The app requests one domain:

- `api.github.com`: in r/AutoGPT only, the app reads the public list of releases of [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/releases) every 15 minutes, and one release by its tag when a moderator syncs it or a release goes missing. For a release with highlights and no post, it also reads the repository's public deployment records of AutoGPT's Discord announcements on that release's tag, and their statuses, to see whether the announcement pinged for it: every 15 minutes in the release's first 2 hours, then hourly until 29 hours after it came out, and 4 more reads a run at most. That's GitHub's public REST API, read without a token unless GitHub limits the app's reads; then the AutoGPT team gives it a GitHub token with no permissions. The app only reads, and sends GitHub nothing about anyone on Reddit. Installs in other subreddits never call it.

## Data

The app keeps, in its own storage on Reddit, separate for each subreddit:

- in r/AutoGPT, one record per release: the release's id, tag and creation date; the id of its post and when it went up; a hash of the post's text; the post's state; how many runs in a row the release was missing from GitHub; whether the app highlighted the post and whether Reddit's filters hold it; the last note it sent; and, until the release is posted, for each of its Discord announcement's records on GitHub, the record's id, when GitHub made it, and whether it says the ping went out, says it didn't, or still says neither 2 hours after it was made;
- in r/AutoGPT also: when it last read GitHub, since when reads have failed, when GitHub asked it to wait, how many reads it made and how many GitHub refused, when it last posted a release by itself, and, when a run runs out of reads of those records, the tag of the release the next run starts after;
- in other subreddits, one record per crosspost: the post's title, the ids of r/AutoGPT's post and of the crosspost, the crosspost's state, when it went up, whether the app highlighted it and whether Reddit's filters hold it, and the last note it sent about it;
- which one-time notes it has sent, and whether its account wears the Bot flair.

Nothing about any redditor is stored. Uninstalling the app deletes all of it.

[Terms](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/.github/community/reddit-app/TERMS.md) · [Privacy](https://github.com/Significant-Gravitas/AutoGPT/blob/dev/.github/community/reddit-app/PRIVACY.md)

## For the AutoGPT team

**The code.** `src/` holds what every feature of the app shares: the server (`index.ts`, `router.ts`), the developer settings (`config.ts`), the Reddit and GitHub clients and a lock. Each feature has a folder beside it. Release posts are `src/releases/`: `home.ts` runs in r/AutoGPT, `crossposts.ts` everywhere else, `render.ts` turns release notes into a post by the same rules as the AutoGPT repository's Discord announcement script, and `pings.ts` reads that script's records of its pings. Each feature's Redis keys and settings start with its name.

```sh
pnpm install
pnpm typecheck
pnpm test        # Vitest with @devvit/test; GitHub and Reddit are faked
pnpm build       # dist/server/index.cjs, which devvit upload builds for itself
```

The tests also read the Discord script's release-note fixtures, in `.github/workflows/scripts/fixtures/release_notes/`.

**Running it.** The app belongs to the Reddit account u/AutoGPT_Official, whose login is in the team's password manager. Anyone on the team holding that login runs these from this folder, on their own machine; no Reddit credential goes into GitHub. The runbook, `docs/engineering/release-announcements.md` in the AutoGPT repository, gives each step in full.

1. In a browser, sign in to Reddit as u/AutoGPT_Official. Then `pnpm install` and `npx devvit login`.
2. The first time only, create the app from a throwaway copy of `devvit.json` and `package.json`, because `devvit init` runs `git init` and `npm install` and rewrites `package.json` wherever it runs. Keep the name `autogpt-official-bot`. If Reddit says it's taken, stop and ask the team.
3. `npx devvit upload` installs a private build in a private test subreddit. Test it there in test mode, against `Significant-Gravitas/reddit-releases-test`.
4. From a clean checkout of the merged commit on `dev`: `pnpm install --frozen-lockfile`, `npx devvit publish --public`, then tag that commit `reddit-app-v<version>`.
5. `npx devvit settings set paused`, answered `on`, stops the app in every subreddit; any other answer lets it run.
6. `npx devvit logout` when you're done: the login it keeps can post as u/AutoGPT_Official.
