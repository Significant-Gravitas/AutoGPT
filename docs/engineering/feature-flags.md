# Feature flags

Every flag is read from PostHog. LaunchDarkly was removed in October 2026
(SECRT-2708), after Dev and Prod had served every flag from PostHog since 16
October. Without `POSTHOG_API_KEY` every flag reads as its code default, which
is what a self-hosted install and CI get. Call sites read through
`evaluate_feature_flag()` on the backend and `useGetFlag` / `useFlagStatus` on
the frontend.

## Retired product rollout flags

The following features are permanent product paths. The backend and browser no
longer evaluate these keys, and their former `FORCE_FLAG_*` /
`NEXT_PUBLIC_FORCE_FLAG_*` overrides have no effect:

- `artifacts-page`
- `hire-experts`
- `skills-hub`
- `onboarding-brain-dump`
- `onboarding-expert-team`
- `graphiti-memory`
- `graphiti-communities-enabled`
- `expert-spend-approval`
- `ai-agent-execution-summary`
- `self-serve-account-deletion`
- `copilot-visual-answers`

The sidebar and search flags, `autogpt-new-layout` and `chat-search`, were
retired separately. Authentication, ownership, user preferences, billing
configuration and provider requirements still apply. Spend approval is bypassed
when `ENABLE_CREDIT=false`. Dream passes, skill learning, voice mode, payments and
other independent rollout controls retain their existing gates.

Memory still requires FalkorDB and configured embedding/model endpoints. The
standard compose and single-container stacks include FalkorDB; custom installs
must provide it. Memory operations can fail when these services are unavailable;
removing the rollout flags does not make missing services a supported no-op.
Community rebuilds and execution summaries can perform model work.

Retired provider definitions can remain during a rolling deployment for older
releases. Removing code consumers does not delete the flags' PostHog
configuration. Use the [Tuesday audit prompt](feature-flag-audit-prompt.md) to
identify further retirement candidates.

## One PostHog project per environment

Dev and Prod each have their own PostHog project, and each project holds its
own flags. A deployment reads its flags from the same project its analytics go
to, the one `POSTHOG_API_KEY` names, and evaluates them locally with that
project's Feature Flags Secure API Key in `POSTHOG_SECRET_KEY`. Where local
evaluation can't decide a read, the SDK asks PostHog's `/flags` endpoint
instead, unless the read is local-only, as a signed-out visitor's own read is.

A flag the code reads but the project doesn't have is served its code default.
The backend still asks `/flags` about it once, because PostHog answers some
flags there that it leaves out of the definitions (one in its newer config
format, for instance). Once `/flags` has had no answer either, the backend
serves the default without asking again for five minutes, so the read costs no
network round trip. Creating the flag takes effect at the next definitions
poll, or within those five minutes for a flag the definitions leave out. CI
fails a pull request whose code declares a flag either project lacks; see
[Adding a flag](#adding-a-flag).

| | Dev | Prod |
|---|---|---|
| PostHog project | [281733](https://eu.posthog.com/project/281733/feature_flags) | [117338](https://eu.posthog.com/project/117338/feature_flags) |
| `POSTHOG_API_KEY`, `POSTHOG_SECRET_KEY` (backend) | Dev project's | Prod project's |
| `NEXT_PUBLIC_POSTHOG_KEY` (Vercel) | Dev project's | Prod project's |

PostHog has no environments within a project, so a flag both deployments read
is defined in each project. The **Projects** tab on the
[flag list](https://eu.posthog.com/project/281733/feature_flags?tab=projects)
and on each flag's page shows a flag across both projects side by side.

A flag is changed in that environment's PostHog project.

**The browser.** The browser gets its flags from the backend's
`GET /api/feature-flags`, which evaluates them through the same path as the
backend's own reads, so the browser and the backend give one answer from one
project. A Vercel preview gets the answer of the backend it calls, and a
backend without PostHog answers `configured: false`, so the browser serves its
own defaults and stops asking. The set of flags it serves is `FrontendFlag` in
`backend/util/feature_flag/frontend.py`. Experiments work the same way:
`useExperiment` fetches the user's stored arm from the backend's experiments
API, so enrolment follows the backend's PostHog project and secret.
`NEXT_PUBLIC_POSTHOG_KEY` only decides where the browser reports exposures.

**What a read sends.** A signed-in read sends PostHog the person properties
`role`, `email`, `email_domain` and `created_at` from the auth user row, and a
caller that knows the visitor's country (the trial offer) adds `country`, the
ISO code from the signed country token. These ride on the read only and are
never stored on the person profile. `country` is our own property, not
PostHog's `$geoip_country_code`: server-side reads get no GeoIP, so a rule on
the country must target `country`. A read of a flag in `EXPERIMENT_FLAGS`
(`backend/util/feature_flag/__init__.py`) also sends `$feature_flag_called`,
which is how PostHog counts an experiment's exposure; no other read sends it.
`chat-connection-upsell` is there, and is read only for someone the ChatGPT
upsell could reach. So is `copilot-gate-judge`, read only when a judge is about
to decide a call for the enforcing approval gate, or an outward call that Auto
would ask about, and never in a chat that works on the person's own computer or
for another chat, or that other people can write in.

**The `environment` property.** Every PostHog flag read the backend makes, its
own and the browser's, carries the person property `environment`: the
backend's `APP_ENV` (`local`, `dev` or `prod`), the same value its analytics
events carry. A release condition can use it in either project like any other
person property. It is only an evaluation input, never stored on a person.

**Splitting signed-out visitors.** A visitor who allowed analytics is bucketed
under `visitor:<their PostHog id>`, but only by conditions their read can
decide: a rollout percentage, `environment` and `is_anonymous`, with no email.
A condition group on another person property or a cohort (the migrated
"email in employees", for one) can't be decided for a visitor, so a visitor
whom no decidable group matches gets the shared signed-out answer instead.
"Employees OR 20%" is then all or nothing for visitors, whichever side the
shared `anonymous` key lands on. For a real 20% of visitors, add
`is_anonymous` is not `true` to the rollout group: the shared answer is then
off, and only each visitor's own bucket turns the flag on.

## Adding a flag

A flag the code declares has to exist in both PostHog projects, Dev and Prod,
before its pull request merges. Without a definition every read is served the
code default, and nobody can switch the flag without a deploy.

1. Declare it in `Flag` (`backend/util/feature_flag/__init__.py`), in
   `FrontendFlag` (`backend/util/feature_flag/frontend.py`) for a flag the
   browser reads, or in `Experiment` (`backend/data/experiments.py`) for an
   experiment. A roster expert's `access_flag` counts as declared too.
2. Create it in [Dev](https://eu.posthog.com/project/281733/feature_flags) and
   [Prod](https://eu.posthog.com/project/117338/feature_flags) with exactly that
   key, in the state that matches the code default:
   - default off, or a payload or experiment flag: switched off, one condition
     at 0%, no payload;
   - default on: switched on, one condition at 100%, saved in one step, so the
     feature is never off in between.
3. Re-run the pull request's "PostHog defines every declared flag" check. A
   check that finds a flag missing asks PostHog again before it fails (below).

Contributors without PostHog access ask a maintainer on the pull request to
create the flag.

**What CI checks.** `.github/workflows/platform-feature-flags-ci.yml` runs on
pull requests that touch the backend or the experts catalog, and in the merge
queue. It reads the keys the code declares from those three enums and the
catalog, without importing the backend, and fails when:

- either project lacks a declared key;
- a project holds one the backend can't evaluate in memory: one with an
  encrypted payload, in PostHog's newer rules format, or evaluated on the
  client only;
- backend code passes a flag reader a string literal instead of an enum
  member, which the check couldn't see.

The failure names each key, the file and line that declare it, and the
projects to create it in. PostHog flags the code no longer declares don't fail
it; the log counts them, and the [Tuesday audit](feature-flag-audit-prompt.md)
decides what to retire.

**Where it reads PostHog.** The check holds no secret and never reads PostHog
itself. `.github/workflows/platform-feature-flags-snapshot.yml` reads both
projects' flag lists once a day, at 06:17 UTC, and publishes the
`posthog-flag-keys` artifact: SHA-256 digests of the keys and nothing else.
Every check, on a pull request, in the merge queue or on a push to `dev` or
`master`, compares the code with the newest snapshot: of the five newest, the
one PostHog was read for last, by the read time inside it.

When that snapshot lacks a flag the code declares, the check asks the
snapshot workflow on `dev` for a fresh read, waits for it, up to about seven
minutes, and checks again. Only that second answer counts, so a flag created
a minute ago passes without anyone refreshing anything. However many checks
fail, PostHog is asked at most once every 10 minutes; a check that finds a
read asked for on `dev` or `master` since then waits for that one. So a flag
created just after a fresh read can fail its check for up to 10 minutes;
re-run it then. A pull request from a fork can't ask: GitHub gives it a
read-only token, so there the newest snapshot decides. A maintainer can also run the snapshot
workflow by hand. A failing check's last line says which happened: PostHog
was read again, a read was asked for but hadn't arrived in time, or none
could be asked for.

With no usable snapshot, none at all or none under 48 hours old, the
comparison with PostHog warns and passes without asking for a read; a
declaration the check can't read, or a string literal passed to a flag
reader, still fails. A check that waits for a fresh read can still use the
snapshot it started with, even if that turns 48 hours old during the wait.
Every fresh read also checks its own branch against what it read, so a flag
deleted in PostHog turns that branch red at the next daily read or the next
check that asks.

**No key.** No PostHog key is stored anywhere. The snapshot job asks GitHub
for an OIDC token and trades it with PostHog for a token that reads one
project's flags for a few minutes, through PostHog's
[workload identity](https://posthog.com/docs/workload-identity). An
organization admin adds a trusted workload in each project, Dev (281733) and
Prod (117338): repository `Significant-Gravitas/AutoGPT`, condition
environment `feature-flag-check`, scope `feature_flag:read`. PostHog trusts
that environment, which only `dev` and `master` can use, so its branch rule is
what keeps other branches out. Never add either workload without that
environment condition: other workflows here can ask for an OIDC token, some
on pull request branches. While PostHog trusts the job in neither project, the
snapshot job writes nothing and passes with a warning. Trusted in only one, it
fails, so add both workloads together. Only a run that reads PostHog checks
this trust, so after adding or removing a trusted workload, run the snapshot
workflow by hand and look at that run. Removing both later turns the
comparison off the same way: checks then warn once the last snapshot is two
days old.

Before adding the trusted workloads, check that both projects define every
flag the code declares, in a state the backend can evaluate in memory. The
first snapshot starts the comparison on every pull request, and a flag either
project lacks fails them all until it is created.

**Removing a flag.** Remove the code first. Delete the PostHog definition once
the release without that code is live, so a rolling deploy never reads a flag
that has gone.

## Sharing PostHog's flag definitions

PostHog evaluates flags locally, in the process, from a set of flag definitions
it polls for every 30 seconds. PostHog
[bills one definitions fetch as ten flag requests](https://posthog.com/docs/feature-flags/local-evaluation),
so a poller in every process makes that bill scale with replica count: at two
polls a minute, each process costs 28,800 flag requests a day whether or not it
reads a single flag.

So one process is elected to refresh the definitions and write them to Redis,
and every other process evaluates from that shared copy. The fleet then costs
one process's worth of polling — 28,800 flag requests a day in total, instead of
28,800 per replica.

This is PostHog's own `FlagDefinitionCacheProvider` interface; the SDK calls it
from its polling thread, never from a flag read, so no request can block on
Redis.

### Settings

| Setting | Default | What it does |
|---|---|---|
| `POSTHOG_FLAG_DEFINITION_CACHE` | `redis` | `redis` shares definitions through Redis; `memory` keeps them in the process; `none` restores one poller per process. |
| `POSTHOG_FLAG_DEFINITION_REFRESH_SECONDS` | `30` | How often the refresher fetches, and how often everyone else re-reads the shared copy. |
| `POSTHOG_FLAG_DEFINITION_CACHE_TTL_SECONDS` | `600` | How long the shared copy stays readable after the last refresh. |

None of them is read unless `POSTHOG_SECRET_KEY` is set — without that key the SDK evaluates over the
wire and has no definitions to share.

**Per environment.** Leave the defaults on `dev` and `prod`: both run several
replicas against a shared Redis, which is what the cache is for. Local
development and CI have no PostHog keys, so none of this is reached; set `POSTHOG_FLAG_DEFINITION_CACHE=memory` if you want to exercise
PostHog locally without Redis.

### What the refresher is

Every process tries `SET <key> <id> NX PX` on one Redis key each time it polls.
The one that gets it fetches the definitions from PostHog and writes them to
Redis; the others read that copy. The winner renews its own lock on every poll,
so it keeps the job. The lock expires two poll intervals after its last renewal,
and the next process to poll takes it, so a refresher that dies is replaced
within 90 seconds at the defaults. One shutting down cleanly releases the lock
immediately, and is replaced on the next poll.

### Telling it is working

One process logs, once, when it takes the job:

```
This process now refreshes the shared PostHog flag definitions (<host>:<pid>:<id>)
```

and the others log `Another process now refreshes the shared PostHog flag
definitions` when they lose it.

The counter `autogpt_posthog_flag_definition_cache_events_total` on `/metrics`
carries the same story, by `outcome`:

| outcome | meaning |
|---|---|
| `refresher` / `stored` | this process holds the lock and wrote its definitions to the shared copy, which it does every poll whether or not PostHog reported a change |
| `follower` / `cached` | this process read the shared copy |
| `stale` | the shared copy has not been rewritten for five poll intervals, so no refresher is writing it; it is served anyway |
| `empty` | nothing in the cache; a process with no definitions yet fetches from PostHog directly, and one that has some keeps them |
| `error` | Redis was unreachable |

Healthy, with N replicas: `stored` increments once per poll on exactly one
process, `cached` once per poll on each of the other N−1, and `empty` and
`error` stay flat.

### Failure modes

| What happens | What the platform does |
|---|---|
| Cache empty at boot | The process fetches from PostHog directly, once, and the refresher fills the cache. |
| Redis unreachable | Every process polls PostHog for itself, as it would without the cache, and logs once per five minutes. Flag reads are unaffected. |
| Shared copy goes stale | It is served anyway, with a warning, while the refresher catches up. Stale definitions beat none. |
| The refresher dies | Its lock expires and another process takes the job on its next poll. |
| A definitions fetch fails | The definitions already in memory stay in use, and the refresher keeps writing that copy to the cache. |

Nothing here can make a flag read wait on Redis: evaluation reads the
definitions already in the process, and only a read they can't decide waits on
PostHog's `/flags`.
