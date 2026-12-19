# AutoGPT release posts

A Reddit app that shares each new release of the AutoGPT Platform. When AutoGPT publishes a release whose notes on GitHub have a "Highlights" section, the app posts those highlights in r/AutoGPT and keeps the post in step with the notes. Any other subreddit that installs the app gets a crosspost of that post.

It posts as its own account, u/autogpt-official-bot, and posts nothing until a moderator turns it on. Moderators can sync or remove any release post from the subreddit's moderator menu. The AutoGPT team runs it, and it stores nothing about any redditor.

## What it does

**In r/AutoGPT**, the app writes the release posts:

- **Posts each release once.** A release is posted when its notes have a `## ✨ Highlights` section. The post copies that section.
- **Only new releases post by themselves.** A release published in the last 24 hours posts within about 15 minutes. An older one waits for a moderator to run **Sync a release post**.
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
- **Body:** the Highlights section as written, then a link to the full release notes, a footer, and a line saying the post was made automatically from the release notes. Headings become bold lines. Images, HTML and code blocks are left out, and only links to AutoGPT's own pages are kept. Usernames written as u/name are broken so nobody is pinged. When the notes mention a breaking change, a line tells people who self-host to read the notes.
- **Length:** a post over 10,000 characters loses whole bullets from the end, and its link reads "More in the full release notes".
- **Flair:** a post or crosspost gets the post flair named in the settings, `Release` by default. The app looks it up by its text and never creates flair. If the subreddit has no such flair, the post goes up without one and modmail hears once. If the subreddit has a `Bot` user flair, the app's account wears it.
- **Community highlight:** off unless the moderators set a number of days. Then each new post or crosspost is highlighted with the Announcement label, in place of the app's last one. A subreddit holds six highlights, and a seventh pushes one out, so the app takes off its own last highlight first and then counts: if six are still up, it adds none and modmail hears once. It never touches a highlight it didn't make, and never puts back one that a person or Reddit took off.

## Settings

Moderators change these in the app's settings for their subreddit.

| Setting | Default | What it does |
| --- | --- | --- |
| Post releases automatically | Off | Off: the app posts nothing by itself, and installing it posts nothing. Outside r/AutoGPT, on means crossposts. |
| Highlight each release post for this many days | 0 | 0 turns highlighting off. r/AutoGPT uses 14. |
| Release post flair | `Release` | The text of an existing post flair. |
| Release post footer, used in r/AutoGPT only | "Try it on agpt.co, or self-host from GitHub", with links | Markdown, shown below the release notes link. Other subreddits' crossposts show r/AutoGPT's post, footer and all. |

The footer's link to agpt.co is tagged `utm_content=r-autogpt`, so AutoGPT can count visits from Reddit. It names the subreddit, not anyone in it.

**Updates are yours to press.** A new version of the app never installs itself. When one is out, a moderator presses Update on the app's page in the App Directory. Until then the version you installed keeps working.

**To stop the app at once,** turn off "Post releases automatically". Uninstalling also stops it, but deletes its records.

## Moderator menu

In the subreddit's moderator menu. The app checks that the person using them is a moderator who can manage posts.

- **Sync a release post:** takes a release tag, such as `autogpt-platform-beta-v0.12.5`. In r/AutoGPT it posts that release, or brings its post back and in line with the notes. Elsewhere it crossposts r/AutoGPT's post for that release, or puts the crosspost back. It has no 24-hour limit.
- **Remove a release post:** takes a tag and removes that release's post or crosspost. It stays removed, whatever happens to the release, until a sync.
- **Check releases now:** runs the 15-minute check straight away.

## When something goes wrong

The app sends a note to the subreddit's modmail, once per release and cause, or once in all where the table says so.

| What happened | What the app does | The note says |
| --- | --- | --- |
| GitHub doesn't answer | Waits until the time GitHub gives, or 15 minutes, and tries again. A release published meanwhile still posts by itself, up to 7 days after it came out | Nothing: the app catches up by itself |
| Reddit's filter holds a new post or crosspost | Approves it, once | Nothing |
| A moderator or Reddit removes a release post in r/AutoGPT | Leaves it removed | Which post, and that a sync puts it back |
| Posting fails, or the app can't tell whether it posted | Stops for that release | Check the subreddit, then sync |
| A release gets highlights after its first 24 hours | Nothing | Run a sync to post it |
| The subreddit has no post flair with the setting's text | Posts without flair | Sent once in all |
| Six highlights are already up | Adds no highlight | Sent once in all |
| Reddit refuses a crosspost, as in a subreddit that doesn't allow them | Tries again while r/AutoGPT's post is under 24 hours old | Sent once in all |
| The post flair, the Bot flair or the highlight can't be set | Keeps the post | What to set by hand |

## Fetch Domains

The app requests one domain:

- `api.github.com`: in r/AutoGPT only, the app reads the public list of releases of [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/releases) every 15 minutes, and one release by its tag when a moderator syncs it or a release goes missing. That's GitHub's public REST API, read without a token unless GitHub limits the app's reads; then the AutoGPT team gives it a GitHub token with no permissions. The app only reads, and sends GitHub nothing about anyone on Reddit. Installs in other subreddits never call it.

## Data

The app keeps, in its own storage on Reddit, separate for each subreddit:

- in r/AutoGPT, one record per release: the release's id and tag, the id of its post, a hash of the post's text, the post's state and the last note it sent; and when it last read GitHub, when GitHub asked it to wait, and how many reads GitHub refused;
- in other subreddits, one record per crosspost: the post's title, the ids of r/AutoGPT's post and of the crosspost, the crosspost's state and when it went up;
- which one-time notes it has sent, and whether its account wears the Bot flair.

Nothing about any redditor is stored. Uninstalling the app deletes all of it.

[Terms](TERMS.md) · [Privacy](PRIVACY.md)

## For the AutoGPT team

**The code.** `src/` holds what every feature of the app shares: the server (`index.ts`, `router.ts`), the developer settings (`config.ts`), the Reddit and GitHub clients and a lock. Each feature has a folder beside it. Release posts are `src/releases/`: `home.ts` runs in r/AutoGPT, `crossposts.ts` everywhere else, and `render.ts` turns release notes into a post by the same rules as the AutoGPT repository's Discord announcement script. Each feature's Redis keys and settings start with its name.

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
