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
3. The sheet appears in #eng-general as one or more code blocks, numbered
   `[sheet 1/2]`, `[sheet 2/2]`. Copy them in order.

`target` **test** runs the script on `master` against the Dev PostHog project
and posts to the test channel. It checks the script as merged: the job runs
only on `master`, so a change still in a pull request can't run there. Try
such a change with the fixture tests, which fake PostHog, GitHub and Discord:

```bash
python -m unittest discover -s .github/workflows/scripts -p "test_release_rollout.py"
```

## What the sheet says

Each flag gets one audience, decided by fixed rules on its PostHog
definition:

| Audience | Means | Words in the sheet |
|---|---|---|
| everyone | switched on, with a condition that matches every user at 100% | not listed, unless it was switched on for everyone since the last release |
| gradual rollout | switched on; the widest condition matching every user is below 100% | `gradual rollout: N% of users` |
| beta | switched on; every condition needs a property or cohort, and not only the employees cohort | `beta: selected users only` |
| internal | switched on; every condition needs the employees cohort | `internal: employees only` |
| off | switched off, archived, or no condition can match | `off` |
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
  - **introduced**: the pull request that first added the flag's key, whole:
    in quotes or as an expert's `access_flag` value, so `new-checkout` is never
    credited to the pull request that added `new-checkout-v2`;
  - **touched**: a pull request in the range whose diff adds or removes the
    key, its `Flag`, `FrontendFlag` or `Experiment` member, or an expert's
    `access_flag` line naming it;
  - **cited**: a pull request number in the flag's PostHog description.
- **What it can't see**: a pull request that works inside a gated feature
  without touching the gate. The sheet's header tells the notes agent so: a
  change belongs to a flag when its code mentions the flag, and also when it
  is plainly about the feature the flag's description names. Only a change
  that belongs to no flag is live for everyone. The agent lists each such call
  in its "Flag check" output for the lead to confirm.
- "Defined in PostHog, no code reads it" lists flags the code no longer
  declares, candidates for the [Tuesday audit](feature-flag-audit-prompt.md).

## The weekly digest

Posted every Thursday morning, after Wednesday's release. It holds:

- each release of the last seven days, with its number of pull requests and
  its Highlights as published;
- every flag whose audience changed during the week, under "Turned on for
  everyone, with no release", "Turned off", "Audience changed" or "Changed and
  changed back" (it ended the week where it started), each with its
  description and the day of its last change of audience;
- the flags in the week's releases that aren't on for everyone;
- counts of targeting edits that didn't change a flag's audience, of config
  changes, of flags the code reads that PostHog doesn't define (they run on
  their code default), of unknown flags, and of flags no code reads.

A production digest reads the flags declared by the code on `master`, which is
what production runs; a test digest reads `dev`'s. Each release's pull
requests run from the release published before it, so a tag that was never
published doesn't cut the range short. The week ends when the job collected
it. A flag changed while the job was reading PostHog is listed as unknown, and
the next week's digest has the change.

It announces nothing publicly. A feature switched on between releases reaches
users' notes through the next release's Highlights, which a person reads
before publishing.

## Setup

| Environment | Branches | PostHog project | Posts to |
|---|---|---|---|
| `release-rollout` | `master` only | Prod (117338) | #eng-general |
| `release-rollout-test` | `master` only | Dev (281733) | a channel in the private test server |

Each environment holds two secrets:

- `POSTHOG_FLAGS_READ_KEY`: a PostHog personal API key with only the
  `feature_flag:read` and `activity_log:read` scopes, limited to that
  environment's project.
- `DISCORD_ROLLOUT_WEBHOOK_URL`: the channel's webhook.

Without either secret the job reads and posts nothing, and passes. The weekly
schedule uses `release-rollout`, so it starts posting once those secrets
exist.

To rotate a key or a webhook, make the new one, replace the secret, then delete
the old one.

The Dev project has no employees cohort, so a test run shows an
employees-only flag as beta.

## When something fails

| What happens | What the job does |
|---|---|
| PostHog's flag list can't be read | Posts one line saying the sheet or digest couldn't be built, with a link to the run, and fails |
| The audit trail can't be read | Posts anyway, with "since unknown" for every date and a first line saying so, and warns |
| The trail stops short of the range | Posts, with a first line saying how far back it reaches |
| Discord refuses or doesn't answer | Stops and fails; the run's log says how many messages went out |

The job's log and summary hold only fixed text, counts, tags and dates. The
sheet and digest themselves go only to the channel.
