# Rollout sheet and weekly shipped digest

The release notes are written from pull request titles, which can't show
feature flags, so on their own they can announce work most users can't reach.
And a flag switched on between releases ships a feature with no release and no
notes. Two posts in the team's **#eng-general** Discord channel close those
gaps:

- **The rollout sheet**, run by hand before a release: which feature flags
  aren't on for everyone, and which pull requests in the release touch each
  one. The release lead pastes it into the release-notes agent.
- **The weekly shipped digest**, posted every Thursday at 09:17 UTC: what the
  releases of the last seven days led with, and every flag whose audience
  changed.

Each is one short message, so that people read it. A line with nothing to say
is left out, and the details stay in PostHog and the release notes. Each posts
under its own name, "Rollout sheet" or "Weekly digest", so Discord sets it
apart from the message before and shows when it came. Both are silent: the
channel shows as unread, and nobody gets a notification.

Both come from `.github/workflows/platform-release-rollout.yml`, which runs
`.github/workflows/scripts/release_rollout.py` on `master`. No model is
involved: fixed rules read PostHog's flag definitions and the repository's
history. Feature flags themselves are described in
[Feature flags](feature-flags.md).

## Running the sheet

1. Open the "AutoGPT Platform - Rollout sheet and weekly digest" workflow in
   GitHub Actions and choose **Run workflow** on `master`.
2. Choose `mode` **sheet** and `target` **production**. Set `from_tag` to the
   last release's tag, such as `autogpt-platform-beta-v0.12.2`, and `to` to
   `dev` (or `master`, or another release tag).
3. The sheet appears in #eng-general. Copy it with Discord's **Copy Text**,
   which keeps the Markdown: right-click the message on a computer, or press
   and hold it on a phone. One message is the rule. If a sheet ever takes more,
   each ends with its number, such as "1 of 2": copy them all, in order.
4. Paste it into the release-notes agent under GitHub's generated notes, with
   one line before it and one after. **Don't leave out the last line**: without
   it, the agent can list a beta feature without saying that it's in beta. It is
   for the agent, so it isn't in the post.

   ```text
   --- rollout sheet ---
   (the sheet)

   This sheet names flags by key only. A change belongs to a flag when its title is plainly about the feature the key names, whether or not the flag lists its PR.
   ```

Runs that post to the same channel wait for each other, so a sheet's messages
never mix with the weekly digest's. The whole run waits, so a sheet is
collected when its turn comes and reads the branch tip of that moment. A `to`
release older than `from_tag` is refused.

`target` **test** runs the script on `master` against the Dev PostHog project
and posts to the test channel. It checks the script as merged: the job runs
only on `master`, so a change still in a pull request can't run there. Try
such a change with the fixture tests, which fake PostHog, GitHub and Discord.
They need `pyyaml` and `requests`, as in
`.github/workflows/repo-workflow-checker.yml`:

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install pyyaml requests
python -m unittest discover -s .github/workflows/scripts -p "test_release_rollout.py"
```

The only text from outside in a post is the digest's titles, which come from
the release notes. They are escaped, so they show as written. Nothing in a post
pings anyone, and links show no preview.

## What the sheet says

```markdown
## v0.12.2 to dev
-# production, at 1a2b3c4d5e
**Now on for everyone:** `new-search` (#101)
**Check by hand:**
- `reply-style`: it has variants (#103)
**Beta:** `theme-editor` (#104, #107), `voice-notes`
**Off:** `old-import`
```

Each flag gets one audience, decided by fixed rules on its PostHog
definition:

| Audience | Means | In the sheet |
|---|---|---|
| everyone | switched on, with a condition that matches every user at 100% | not listed, unless it was switched on for everyone since the last release: then under "Now on for everyone" |
| gradual rollout | switched on; the widest condition matching every user is below 100% | "N% of users" |
| beta | switched on; every condition needs a property or cohort, and not only the employees cohort | "Beta" |
| internal | switched on; every condition needs the employees cohort | "Internal" |
| off | switched off or archived, whatever its conditions say, or no condition can match | "Off" |
| config | the flag carries a value (a payload, variants, remote configuration), or the code reads it as a value | not listed, unless it has variants and a pull request in the range touches it: then under "Check by hand" |
| unknown | anything the rules don't cover, such as a condition on another flag or on the deployment, a flag evaluated only in some contexts or that stops at its first matching condition, a flag changed while the sheet was being read, or a flag the code reads that PostHog doesn't define | under "Check by hand", with the reason |

Every doubt lands in **unknown**, because calling a restricted feature
"everyone" would announce something users can't get. Archived flags are read
too, and count as off. A flag that goes from unknown to everyone, for example by
leaving an experiment, counts as now on for everyone. A rollout percentage shows
one decimal, and never reads as 0% while it reaches anyone or as 100% while it
leaves anyone out.

Look up each flag under "Check by hand" in PostHog before you announce what its
pull requests add. For one with variants, see who gets which: one variant can be
the feature and another no feature at all.

The numbers after a flag are the pull requests in the range that touch it:
their diff adds or removes the key, its `Flag`, `FrontendFlag` or `Experiment`
member, or an expert's `access_flag` line naming it. The flags with any come
first in their group. A flag now on for everyone also names the pull request
that first declared it, which says what the feature is even when an earlier
release carried it. A comment that quotes the key doesn't declare it, nor does
a longer key such as `new-checkout-v2`, and a bare `null` names no key.

**What it can't see** is a pull request that works inside a gated feature
without touching the gate. That is why flags with no pull requests are listed
too, except those with variants, and why the agent is told to go by the
feature's name. Finding no flag for a change doesn't prove it is live, so read
the agent's "Flag check" before you publish, and look a flag up in PostHog when
its key doesn't say what it is for.

## The weekly digest

```markdown
## Shipped 3 Dec to 10 Dec
[v0.12.3](https://github.com/Significant-Gravitas/AutoGPT/releases/tag/autogpt-platform-beta-v0.12.3), 61 PRs
- Resize your sidebar
- More AI models and blocks
**Flag changes:**
- `new-search`: beta → **everyone**
**Not on for everyone yet:** `theme-editor` (beta)
```

Posted every Thursday morning, after Wednesday's release:

- **What shipped**: the bold start of each bullet under the release notes'
  Highlights or, when they have none, under "In this release". Work in progress
  is left out. It shows five at most, each release's first before any other's
  second, as the notes put what matters most first.
- **Flag changes**: each audience a flag had during the week, the last one in
  bold. "new" is a flag created that week, which ran on its code default until
  then. A flag the code reads that was deleted from PostHog is listed as such.
  "can't tell" is a flag that changed while PostHog was being read, that was
  linked to an experiment or an early-access feature during the week, that was
  edited and stayed unknown, or that was deleted after the week ended.
- **Not on for everyone yet**: the flags that pull requests in the week's
  releases touch, with who has each one as the digest is posted. Unlike the
  sheet, it leaves out flags with variants.

The week runs from one Thursday at 09:17 UTC, the schedule's time, to the
next, whenever the job actually starts. A late run neither drops a change nor
reports it twice, and a run by hand covers the last full week. A change at
09:17 itself belongs to the week that starts then.

A production digest reads the flags declared by the code on `master`, which is
what production runs; a test digest reads `dev`'s. Each release's pull
requests run from the release published before it, so a tag that was never
published doesn't cut the range short.

It announces nothing publicly. A feature switched on between releases reaches
users' notes through the next release's Highlights, which a person reads
before publishing.

## Setup

| Environment | Branches | PostHog project | Posts to |
|---|---|---|---|
| `release-rollout` | `master` only | Prod (117338) | #eng-general |
| `release-rollout-test` | `master` only | Dev (281733) | a channel in the private test server |

No PostHog key is stored anywhere. The report job asks GitHub for an OIDC
token and trades it with PostHog for a token that reads one project for a few
minutes, through PostHog's
[workload identity](https://posthog.com/docs/workload-identity). PostHog gives
that token the scopes of a trusted workload, which an organization admin adds
in each project:

| PostHog project | Repository | Condition | Scopes |
|---|---|---|---|
| Prod (117338) | `Significant-Gravitas/AutoGPT` | environment `release-rollout` | `feature_flag:read`, `activity_log:read` |
| Dev (281733) | `Significant-Gravitas/AutoGPT` | environment `release-rollout-test` | `feature_flag:read`, `activity_log:read` |

PostHog trusts the environment, so the environment's branch rule is what keeps
other branches out: keep both on `master` only. GitHub creates an environment
a job names without any rules, so set the rule before adding the trusted
workload. Only the report job is in an environment; the collect job, which
reads git history, can't ask for an OIDC token at all.

Never add one of these trusted workloads without its environment condition.
Other workflows in this repository can ask for an OIDC token, some on pull
request branches, and a condition their jobs can meet would hand them this
project's flags. For a tighter fit, a workload can also pin `job_workflow_ref`
to `Significant-Gravitas/AutoGPT/.github/workflows/platform-release-rollout.yml@refs/heads/master`.

Each environment holds one secret, `DISCORD_ROLLOUT_WEBHOOK_URL`: the
channel's webhook. Discord has nothing like workload identity. Without the
webhook, the report job reads nothing from PostHog, posts nothing and passes.
The collect job still runs first: it reads git and, for a digest, GitHub's
release list, and the run fails if that does. The weekly schedule uses
`release-rollout`, so it starts posting once that secret exists. Add the
webhook last, after the trusted workload: with the webhook but no workload,
each run posts a failure line to the channel.

To rotate the webhook, make a new one, replace the secret, then delete the old
one. Nothing needs rotating on the PostHog side: each token lasts minutes, and
disabling or deleting the trusted workload stops its tokens within about ten
seconds, as PostHog's
[trusted workloads page](https://posthog.com/docs/workload-identity/trusted-workloads)
says.

The Dev project has no employees cohort, so a test run shows an
employees-only flag as beta.

## When something fails

| What happens | What the job does |
|---|---|
| PostHog's flag list can't be read | Posts one line saying the sheet or digest couldn't be built, with a link to the run, and fails |
| PostHog doesn't trust the job when it reads the flag list | The same, and the line names the project, repository and environment to add a trusted workload for |
| PostHog's token runs out mid-run | Trades a fresh OIDC token for a new one and carries on. A run gets at most five tokens, the first included |
| PostHog rate-limits the token trade | Waits as long as PostHog's `Retry-After` says, up to a minute in all, then fails as above |
| The audit trail can't be read, or not back to the start of the range | Posts anyway and says so: the sheet that flags turned on since the last release may be missing, the digest that flag changes couldn't be read. When PostHog refused, the warning in the run's log says why |
| Discord refuses or doesn't answer | Stops and fails; the run's log says how many messages went out |

The job's log and summary hold only fixed text, counts, tags and dates. The
sheet and digest themselves go only to the channel.

To try a failed post again, check the channel first: messages that went out
stay there, and a retry posts every message again. Re-running only the failed
report job posts the facts collected the first time, which the run keeps for
a week. Re-running every job collects them again: a sheet then reads its
range's tip afresh, and a digest covers the last full week as of the re-run.
After a week only that second way works, so a digest can't be posted again for
a week that has already passed.
The line under a sheet's title names the commit its facts were collected at,
such as "at 1a2b3c4d5e", so a sheet posted again still says which tip it covers.
