# Rollout sheet and weekly shipped digest

The release notes are written from pull request titles, which can't show
feature flags, so on their own they can announce work most users can't reach.
And a flag switched on between releases ships a feature with no release and no
notes. Two posts in the team's **#eng-general** Discord channel close those
gaps:

- **The rollout sheet**, run by hand before a release: which feature flags
  aren't on for everyone, since when, and which pull requests in the release
  touch each one. The release lead pastes it into the release-notes agent
  under GitHub's generated notes, after a line `--- rollout sheet ---`.
- **The weekly shipped digest**, posted every Thursday at 09:17 UTC: the
  releases of the last seven days, with their Highlights as published, and
  every flag whose audience changed.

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
3. The sheet appears in #eng-general as one or more messages. When it takes
   several, small print over each says which part it is, such as "part 1 of
   3". Copy them in order with Discord's **Copy Text**, which keeps the
   Markdown: right-click a message on a computer, or press and hold it on a
   phone. The short sections come first and the long "Not on for everyone"
   list last, so a sheet that passes the 12-message cap loses whole flags from
   the end of that list first. A final line says how many lines were cut; look
   up the flags they held in PostHog before you publish the notes.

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

Both posts are Discord Markdown. Text from outside, such as a flag's
description, is escaped, so it shows as written. Highlights keep their bold
text and lists, but a link in them keeps only its text: each release's title
links to its full notes. Nothing in a post pings anyone or shows a link
preview.

## What the sheet says

Each flag gets one audience, decided by fixed rules on its PostHog
definition:

| Audience | Means | Words in the sheet |
|---|---|---|
| everyone | switched on, with a condition that matches every user at 100% | not listed, unless it was switched on for everyone since the last release |
| gradual rollout | switched on; the widest condition matching every user is below 100% | `gradual rollout: N% of users` |
| beta | switched on; every condition needs a property or cohort, and not only the employees cohort | `beta: selected users only` |
| internal | switched on; every condition needs the employees cohort | `internal: employees only` |
| off | switched off or archived, whatever its conditions say, or no condition can match | `off` |
| config | the flag carries a value (a payload, variants, remote configuration), or the code reads it as a value | counted, never listed |
| unknown | anything the rules don't cover, such as a condition on another flag or on the deployment, a flag evaluated only in some contexts or that stops at its first matching condition, a flag changed while the sheet was being read, or a flag the code reads that PostHog doesn't define | listed under "Unknown, check by hand" with the reason and the pull requests that mention it |

Every doubt lands in **unknown**, because calling a restricted feature
"everyone" would announce something users can't get. The notes agent never
writes about config or unknown flags. Archived flags are read too, and count
as off. A rollout percentage shows one decimal, and never reads as 0% while it
reaches anyone or as 100% while it leaves anyone out.

- **Since when** comes from PostHog's audit trail: the newest change that
  moved the flag into its current audience. Creating the flag in PostHog
  counts, because before that the code ran on its default. When the trail has
  no such change, the sheet says "since before" the earliest date the trail
  confirms. When it meets a change it can't undo, such as linking the flag to
  an experiment or an early-access feature, it says "since" that day "or
  earlier".
- **Which pull requests** belong to a flag, strongest first:
  - **introduced**: the pull request that first declared the key, as an enum
    member set to it or an expert's `access_flag` naming it. A comment that
    quotes the key doesn't count, nor does a longer key such as
    `new-checkout-v2`, and a bare `null` names no key;
  - **touched**: a pull request in the range whose diff adds or removes the
    key, its `Flag`, `FrontendFlag` or `Experiment` member, or an expert's
    `access_flag` line naming it;
  - **cited**: a pull request number in the flag's PostHog description.
- **What it can't see**: a pull request that works inside a gated feature
  without touching the gate. The sheet's header tells the notes agent so: a
  change belongs to a flag when its code mentions the flag, and also when it
  is plainly about the feature the flag's description names. Finding no flag
  for a change doesn't prove it is live: when the agent can't tell, it lists
  the change in its "Flag check" output for the lead to confirm instead of
  calling it live.
- "Defined in PostHog, no code reads it" lists flags the code no longer
  declares, candidates for the [Tuesday audit](feature-flag-audit-prompt.md).

## The weekly digest

Posted every Thursday morning, after Wednesday's release. It holds:

- each release of the last seven days, with its number of pull requests and
  its Highlights as published;
- every flag whose audience changed during the week, under "Turned on for
  everyone", "Turned off", "Audience changed" or "Changed and changed back"
  (it ended the week where it started), each with its description and the day
  of its last change of audience. "Audience changed" also holds a flag the
  code reads that was deleted from PostHog during the week, as now running on
  its code default, and one created switched off, which turned off nothing
  PostHog knew of;
- the flags in the week's releases not known to be on for everyone when the
  week ended, each with its pull requests: restricted ones with their
  audience, and doubtful ones as unknown or on their code default, so no
  release pull request behind a gate drops out of sight. It's left out in a
  week with no release;
- counts of targeting edits that didn't change a flag's audience, of config
  changes, of flags the code reads that PostHog doesn't define (they run on
  their code default), of unknown flags, and of flags no code reads.

The week runs from one Thursday at 09:17 UTC, the schedule's time, to the
next, whenever the job actually starts. A late run neither drops a change nor
reports it twice, and a run by hand covers the last full week. A change at
09:17 itself belongs to the week that starts then.

A production digest reads the flags declared by the code on `master`, which is
what production runs; a test digest reads `dev`'s. Each release's pull
requests run from the release published before it, so a tag that was never
published doesn't cut the range short. A flag changed while the job was
reading PostHog is listed as unknown, and the next week's digest has the
change. So is a flag deleted after the week ended: it still existed at the
week's end, with an audience the deletion doesn't record.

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
| The audit trail can't be read | Posts anyway, with a first line saying so, and warns. The sheet says "since unknown" for every date; the digest says changes of audience weren't read, rather than listing none. If PostHog stopped trusting the job during the read, the warning in the run's log names the project, repository and environment |
| The trail stops short of the range | Posts, with a first line saying how far back it reaches. The digest then shows no changes of audience, as each would start the week from the wrong audience. If the trail doesn't reach the week's end either, its release list says who has each flag as read, and says so |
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
such as "to `dev` at `1a2b3c4d5e`", so a sheet posted again still says which
tip it covers.
