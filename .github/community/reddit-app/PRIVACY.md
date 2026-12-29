# Privacy: AutoGPT's Reddit app

The Reddit app `autogpt-official-bot` posts AutoGPT Platform release announcements in r/AutoGPT and crossposts them to the other subreddits that install it. Determinist Ltd, the company behind AutoGPT, runs it.

**What it reads.**
- In r/AutoGPT only: AutoGPT's public list of releases on GitHub, and the public records there of which releases AutoGPT's Discord announcements pinged for, through `api.github.com`.
- On Reddit, in each subreddit that installs it: the app account's own posts, the subreddit's flairs and community highlights, and, when someone uses one of its menu items, whether that person is a moderator who can manage posts.

**What it stores,** in the storage Reddit gives each installation of the app:
- in r/AutoGPT, one record per release: the release's id, tag and creation date; the id of the app's post about it and when it went up; a hash of the post's text; the post's state; how many runs in a row the release was missing from GitHub; whether the app highlighted the post and whether Reddit's filters hold it; the last note it sent to modmail; and, until the release is posted, for each of its Discord announcement's records on GitHub, the record's id, when GitHub made it, and whether it says the ping went out, says it didn't, or still says neither 2 hours after it was made;
- in r/AutoGPT also: when it last read GitHub, since when its reads have failed, when GitHub asked it to wait, how many reads it made and how many GitHub refused, when it last posted a release by itself, and, when a run runs out of reads of those records, the tag of the release the next run starts after;
- in other subreddits, one record per crosspost: the post's title, the ids of r/AutoGPT's post and of the crosspost, the crosspost's state, when it went up, whether the app highlighted it and whether Reddit's filters hold it, and the last note it sent to modmail about it;
- which one-time notes it has sent to modmail, and whether the app's account wears the subreddit's Bot flair.

**What it doesn't store or send.** Nothing about any redditor: no usernames, user ids, votes, comments or messages. It sends GitHub nothing about anyone on Reddit, and sends no data anywhere else. Its notes to moderators go to the subreddit's modmail, on Reddit.

**The link to agpt.co.** The post's footer links to agpt.co with a tag that names r/AutoGPT, so AutoGPT can count visits from Reddit. It says nothing about who clicked. A visit to agpt.co falls under agpt.co's own privacy policy.

**Logs.** Each decision the app makes is logged with the release's tag and the post's id, for the AutoGPT team. Reddit shows the team up to 7 days of them.

**Deleting it.** Uninstalling the app from a subreddit deletes everything it stored there.

**Questions:** open an issue at [github.com/Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/issues), or message the moderators of r/AutoGPT.
