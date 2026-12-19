# AutoGPT release posts

A Reddit app for r/AutoGPT. When a new version of the AutoGPT Platform comes out, the app posts its highlights to the subreddit, and keeps that post in step with the release notes on GitHub. It is made by the AutoGPT team for its own subreddit.

It posts as its own account, u/autogpt-releases. Moderators turn it on, and can sync or remove any release post from the subreddit's moderator menu. It reads AutoGPT's public release notes on GitHub, and stores nothing about any redditor.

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
- **Flair:** the post flair set in the settings, `Release` by default. The app looks it up by its text and never creates flair; if it's missing, the post goes up without it and modmail hears. The app's account wears the `Bot` user flair, if the subreddit has one.
- **Community highlight:** each new post is highlighted for 14 days with the Announcement label, in place of the last release's. The app only moves highlights it made, and never puts back one that a person or Reddit took off.

## Settings

Moderators change these in the app's settings for the subreddit.

| Setting | Default | What it does |
| --- | --- | --- |
| Post releases automatically | Off | Off: the app posts nothing by itself. Installing it posts nothing. |
| Highlight each release post for this many days | 14 | 0 turns highlighting off. |
| Post flair | `Release` | The text of an existing post flair. |
| Footer | "Try it on agpt.co, or self-host from GitHub", with links | Markdown, shown below the release notes link. `{version}` becomes the release's version, such as `v0.12.5`. |

**To stop it at once,** turn off "Post releases automatically". Uninstalling also stops it, but deletes its records.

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
| The flair or the highlight can't be set | Keeps the post | What to set by hand |
| A release gets highlights after its first 24 hours | Nothing | Run a sync to post it |

## Fetch Domains

The app requests one domain:

- `api.github.com`: reads the public list of releases of [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/releases) every 15 minutes, and one release by its tag when a moderator syncs it or a release goes missing. That's GitHub's public REST API, with no token. The app only reads, and sends GitHub nothing about anyone on Reddit.

## Data

The app keeps, in its own storage on Reddit, one record per release: the release's id and tag, the id of its post, a hash of the post's text, the post's state and the last note it sent. It also keeps when it last read GitHub and how many reads GitHub refused. Nothing about any redditor is stored. Uninstalling the app deletes all of it.

[Terms](TERMS.md) · [Privacy](PRIVACY.md)

## For developers

The code is in `src/`; `src/render.ts` turns release notes into a post with the same rules as the Discord announcement script. The team's runbook, with how the app is uploaded and tested, is `docs/engineering/release-announcements.md` in the AutoGPT repository.

```sh
pnpm install
pnpm typecheck
pnpm test        # Vitest with @devvit/test; GitHub and Reddit are faked
pnpm build       # dist/server/index.cjs, which devvit upload runs for itself
```

The tests also read the Discord script's release-note fixtures, in `.github/workflows/scripts/fixtures/release_notes/`.

**Test mode.** Two developer settings, set with `npx devvit settings set testSubreddit` and `npx devvit settings set testRepository`, name a test subreddit and a public repository, as `owner/name`, with test releases. In that one subreddit the app reads that repository and posts without the moderators' switch. Everywhere else they change nothing.
