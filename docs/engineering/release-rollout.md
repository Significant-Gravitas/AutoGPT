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

`target` **test** reads the Dev PostHog project and posts to the test channel;
use it to try a change to the script.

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
| unknown | anything the rules don't cover, such as a condition on another flag or on the deployment, or a flag the code reads that PostHog doesn't define | listed under "Unknown, check by hand" with the reason |

Every doubt lands in **unknown**, because calling a restricted feature
"everyone" would announce something users can't get. The notes agent never
writes about config or unknown flags.

- **Since when** comes from PostHog's audit trail: the newest change that
  moved the flag into its current audience. When the trail has no such change,
  the sheet says "since before" the earliest date the trail confirms. A flag's
  creation date is never used as the day it went live.
- **Which pull requests** belong to a flag, strongest first:
  - **introduced**: the pull request that first added the flag's key;
  - **touched**: a pull request in the range whose diff adds or removes the
    key, or its `Flag`, `FrontendFlag` or `Experiment` member;
  - **cited**: a pull request number in the flag's PostHog description.
- **What it can't see**: a pull request that works inside a gated feature
  without touching the gate. The notes agent matches those from titles and
  lists each such call in its "Flag check" output for the lead to confirm.
- "Defined in PostHog, no code reads it" lists flags the code no longer
  declares, candidates for the [Tuesday audit](feature-flag-audit-prompt.md).

## The weekly digest

Posted every Thursday morning, after Wednesday's release. It holds:

- each release of the last seven days, with its number of pull requests and
  its Highlights as published;
- flags switched on for everyone, opened to more people, or turned off or
  narrowed during the week, each with its description and date;
- the flags in the week's releases that aren't on for everyone;
- counts of targeting edits that didn't change a flag's audience, of config
  changes, of unknown flags, and of flags no code reads.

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
