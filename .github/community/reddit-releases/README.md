# AutoGPT release posts

A Reddit app that posts each new release of the AutoGPT Platform to your subreddit. When AutoGPT publishes a release whose notes on GitHub have a "Highlights" section, the app posts those highlights and keeps the post in step with the notes. The AutoGPT team made it for r/AutoGPT, and any subreddit that wants AutoGPT's release posts can install it.

It posts as its own account, u/autogpt-releases, and posts nothing until a moderator turns it on. Moderators can sync or remove any release post from the subreddit's moderator menu. The app reads AutoGPT's public release notes on GitHub, and stores nothing about any redditor.

## What it does

- **Posts each release once.** A release is posted when its notes have a `## ✨ Highlights` section. The post copies that section.
- **Only new releases post by themselves.** A release published in the last 24 hours posts within about 15 minutes. An older one waits for a moderator to run **Sync a release post**.
- **Keeps the post in step.** Editing the release notes edits the post. If the Highlights section is taken out, the post is cut down to its links; putting it back restores it.
- **Takes the post down when the release goes.** If the release is deleted on GitHub, or moved back to a draft, the app removes its post as a moderator, which can be undone. Publishing the release again under the same tag brings the same post back.
- **Never posts** prereleases, drafts, or anything that isn't an AutoGPT Platform release.
- **Tells the moderators** in modmail when a release post needs a person (see below).

## The post

- **Title:** `AutoGPT Platform v0.12.5 is out`. Reddit titles can't be edited, so the title never quotes the notes.
- **Body:** the Highlights section as written, then a link to the full release notes, the footer from the settings, and a line saying the post was made automatically from the release notes. Headings become bold lines. Images, HTML and code blocks are left out, and only links to AutoGPT's own pages are kept. Usernames written as u/name are broken so nobody is pinged. When the notes mention a breaking change, a line tells people who self-host to read the notes.
- **Length:** a post over 10,000 characters loses whole bullets from the end, and its link reads "More in the full release notes".
- **Flair:** the post flair named in the settings, `Release` by default. The app looks it up by its text and never creates flair. If the subreddit has no such flair, the post goes up without one and modmail hears. If the subreddit has a `Bot` user flair, the app's account wears it.
- **Community highlight:** each new post is highlighted with the Announcement label for the days set in the settings, in place of the last release's post. The app only moves highlights it made, and never puts back one that a person or Reddit took off. A subreddit holds six highlights, and highlighting a seventh post drops the last one, so a subreddit whose six are taken should set the days to 0.

## Settings

Moderators change these in the app's settings for their subreddit.

| Setting | Default | What it does |
| --- | --- | --- |
| Post releases automatically | Off | Off: the app posts nothing by itself, and installing it posts nothing. |
| Highlight each release post for this many days | 14 | 0 turns highlighting off. |
| Release post flair | `Release` | The text of an existing post flair. |
| Release post footer | "Try it on agpt.co, or self-host from GitHub", with links | Markdown, shown below the release notes link. `{subreddit}` becomes the subreddit's name, in lowercase. |

The default footer's link to agpt.co is tagged `utm_content=r-<subreddit>`, so AutoGPT can count visits from each subreddit. It names the subreddit, not anyone in it. Edit the footer to drop the tag.

**To stop the app at once,** turn off "Post releases automatically". Uninstalling also stops it, but deletes its records.

## Moderator menu

In the subreddit's moderator menu. The app checks that the person using them is a moderator who can manage posts.

- **Sync a release post:** takes a release tag, such as `autogpt-platform-beta-v0.12.5`, and posts that release, or brings its post back and in line with the notes. It has no 24-hour limit.
- **Remove a release post:** takes a tag and removes that release's post. It stays removed, whatever happens to the release, until a sync.
- **Check releases now:** runs the 15-minute check straight away.

## When something goes wrong

The app sends a note to the subreddit's modmail, once per release and cause.

| What happened | What the app does | The note says |
| --- | --- | --- |
| GitHub doesn't answer | Tries again in 15 minutes | Nothing, unless no read has worked for 6 hours |
| Reddit's filter holds the new post | Approves its own post, once | Only if the post is removed again |
| A moderator or Reddit removes the post | Leaves it removed | Which post, and that a sync puts it back |
| Posting fails, or the app can't tell whether it posted | Stops for that release | Check the subreddit, then sync |
| The post flair is missing, or the flair or highlight can't be set | Keeps the post | What to set by hand |
| A release gets highlights after its first 24 hours | Nothing | Run a sync to post it |

## Fetch Domains

The app requests one domain:

- `api.github.com`: reads the public list of releases of [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/releases) every 15 minutes, and one release by its tag when a moderator syncs it or a release goes missing. That's GitHub's public REST API, with no token. The app only reads, and sends GitHub nothing about anyone on Reddit.

## Data

The app keeps, in its own storage on Reddit, one record per release: the release's id and tag, the id of its post, a hash of the post's text, the post's state and the last note it sent. It also keeps when it last read GitHub and how many reads GitHub refused. Nothing about any redditor is stored. Uninstalling the app deletes all of it.

[Terms](TERMS.md) · [Privacy](PRIVACY.md)

## For the AutoGPT team

**The code.** `src/` holds what any feature of the app shares: the server (`index.ts`, `router.ts`), the Reddit and GitHub clients and a lock. Each feature has a folder beside it; release posts are `src/releases/`, where `render.ts` turns release notes into a post with the same rules as the AutoGPT repository's Discord announcement script. Each feature's Redis keys and settings start with its name.

```sh
pnpm install
pnpm typecheck
pnpm test        # Vitest with @devvit/test; GitHub and Reddit are faked
pnpm build       # dist/server/index.cjs, which devvit upload runs for itself
```

The tests also read the Discord script's release-note fixtures, in `.github/workflows/scripts/fixtures/release_notes/`.

**Running it.** The app belongs to the Reddit account u/AutoGPT_Official, whose login is in the team's password manager. Anyone on the team holding that login runs these, from this folder, on their own machine; no Reddit credential goes into GitHub. The runbook, `docs/engineering/release-announcements.md` in the AutoGPT repository, says more about each step.

1. In a browser, sign in to Reddit as u/AutoGPT_Official. Then `pnpm install` and `npx devvit login`.
2. The first time only, create the app on Reddit from a copy outside the repository, because `devvit init` runs `git init` and `npm install` and rewrites `package.json` wherever it runs. Copy `devvit.json` and `package.json` into a new empty folder, run `npx --yes devvit@<version in package.json> init` there, accept Reddit's developer terms if asked, keep the name, then delete the folder.
3. `npx devvit upload` makes a private build and installs it in a private test subreddit, whose name it prints. The first upload writes that name into `devvit.json` as `dev.subreddit`; keep that out of commits.
4. Test mode: `npx devvit settings set testSubreddit` and `npx devvit settings set releasesTestRepository` each ask for a value: the test subreddit, and `Significant-Gravitas/reddit-releases-test`, a public repository that holds test releases only. In that one subreddit the app reads that repository and posts without the moderators' switch; everywhere else the two settings change nothing. `npx devvit logs <test subreddit>` shows each decision.
5. In the app's developer settings on developers.reddit.com, link the [Terms](TERMS.md) and [Privacy](PRIVACY.md) pages on GitHub.
6. From a clean checkout of `dev`: `pnpm install --frozen-lockfile`, then `npx devvit publish --public`. Reddit reviews every version.
7. An approved version doesn't install itself: a moderator of r/AutoGPT with full permissions installs the app, or presses Update, on its page on developers.reddit.com.
8. `npx devvit logout` when you're done: the login it keeps can post as u/AutoGPT_Official.
