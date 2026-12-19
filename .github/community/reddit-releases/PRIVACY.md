# Privacy: AutoGPT release posts

The Reddit app `autogpt-releases` posts AutoGPT Platform release announcements in r/AutoGPT. Determinist Ltd, the company behind AutoGPT, runs it.

**What it reads.**
- AutoGPT's public list of releases on GitHub, through `api.github.com`, with no token.
- On Reddit: its own posts, the subreddit's flairs and community highlights, and, when someone uses one of its menu items, whether that person is a moderator who can manage posts.

**What it stores,** in the storage Reddit gives each installation of the app:
- one record per release: the release's id and tag, the id of the app's post about it, a hash of the post's text, the post's state, and the last note it sent to modmail;
- when it last read GitHub, and how many of its reads GitHub refused.

**What it doesn't store or send.** Nothing about any redditor: no usernames, user ids, votes, comments or messages. It sends GitHub nothing about anyone on Reddit, and sends no data anywhere else. Its notes to moderators go to the subreddit's modmail, on Reddit.

**Logs.** Each decision the app makes is logged with the release's tag and the post's id, for the app's developer. Reddit shows the developer up to 7 days of them.

**Deleting it.** Uninstalling the app from a subreddit deletes everything it stored there.

**Questions:** message the r/AutoGPT moderators, or open an issue at [github.com/Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT/issues).
