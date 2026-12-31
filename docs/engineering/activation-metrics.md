# Activation Metrics & Experiments

How the platform measures activation, retention and unit economics across
every surface (classic agents, Autopilot, experts, schedules), and how to run
an A/B/C experiment whose results can be sliced in both PostHog and Looker.

This page is the contract between engineering and go-to-market: the event
names, the SQL views and the definitions below are the ones dashboards should
be built on. Change a definition here and in every view that repeats it: the
task predicate is spelled out in `user_task_daily`, `user_lifecycle`,
`retention_task_weekly` and `unit_economics_monthly` until a shared base view
exists, so a change to one must be made in all four.

## Where each tool fits

| Tool | Owns | Reads |
| --- | --- | --- |
| **Postgres `analytics.*` views** | The numbers. Every metric below is a view in `autogpt_platform/analytics/queries/`. | Primary tables (`platform.*`, `auth.*`). |
| **Looker Studio** | GTM dashboards. | Only `analytics.*` views, via the `analytics_readonly` role. |
| **PostHog** | Funnels, session replay, feature flags (on/off, rollouts, targeting), experiment bucketing and significance testing. | Frontend autocapture + the server-side activation events below. Can also read `analytics.*` as a data-warehouse source. |
| **DataFast** | Marketing attribution: which channel brought a visitor who signed up and paid. No in-app events; PostHog has those. | Its script (visits, the `/tour` goals, and `tour_cta_click` from the logged-out marketplace sidebar), the server-side `signup` goal, and its visitor ids in Stripe Checkout metadata for purchases. |
| **Admin dashboard** | Ops views: platform costs, copilot usage export, execution accuracy. | Backend admin routes. |
| **Sentry** | Errors and stack traces behind `agent_run_finished` with `status: failed`. | — |

## Definitions

- **Task**: a unit of work a person asked for *now*. Either a human-started
  agent run (`triggerSource` in `manual`, `api`) or a human chat turn (a
  `user` message in an Autopilot or expert session whose origin is not
  `automation`). A run the copilot tool started (`triggerSource` = `copilot`)
  is counted once, through the chat turn that asked for it. Dry runs, nested
  sub-graph runs and dream/memory sessions are never tasks.
- **Automated task**: a schedule fire, a webhook trigger, or a scheduled
  follow-up turn. Counted separately so "people doing things" and "agents
  running" can be compared.
- **Activated**: at least 3 tasks on at least 2 distinct days within 14 days
  of signup. (`analytics.user_lifecycle.activated`)
- **Last active**: latest of last task, last visit, last scheduled run,
  falling back to signup. Because a scheduled run counts, an account whose
  schedule fires daily is never `stale_*` or `churned_30d` while it keeps
  firing; `retention_task_weekly` deliberately ignores schedules and measures
  people coming back. Use the one that matches the question.
- **Login / visit**: a session row, from `auth.sessions` (Supabase, history
  up to the Better Auth cutover on 2026-07-30) or `platform.UserAuthSession`
  (Better Auth, everything since). Every login column reads both.
- **Stale**: no activity in 14 / 30 days (`stale_14d`, `stale_30d`).
- **Churned (30d)**: had at least one task ever, signed up more than 30 days
  ago, no activity in the last 30 days.
- **Never activated (30d)**: signed up more than 30 days ago and never did a task.
- **Cost to us**: `PlatformCostLog.costMicrodollars`, our real provider spend,
  split into agent (block runs), copilot (turns) and background (dream passes).
- **Credits charged**: `CreditTransaction` `USAGE` rows, in cents. A run
  billed to an organisation writes `OrgCreditTransaction` instead; the credit
  columns in `user_task_daily`, `user_lifecycle` and `unit_economics_monthly`
  include those rows under the user who initiated them (`initiatedByUserId`),
  while cost stays with the acting user, so per-user margin stays comparable
  for org members.

## Activation events (PostHog)

Emitted server-side by `backend/util/product_analytics.py` with
`distinct_id = user id`, so they join the frontend's `posthog.identify`.
Every event carries `environment` and `source: "platform"`.

| GTM asked for | Event | Fires when | Key properties |
| --- | --- | --- | --- |
| run_agent | `agent_run_started` without `expert_id` | A person starts an agent run (UI, API key, copilot tool). Not schedules, webhooks, sub-graphs or dry runs. | `via`, `via_ref`, `graph_id`, `graph_exec_id` |
| run_autopilot | `chat_message_sent` without `expert_id` | A person sends a message in an Autopilot chat. | `chat_session_id`, `origin` (`web`, `slack`, `telegram`, `discord`) |
| run_expert | `chat_message_sent` / `agent_run_started` with `expert_id` | A person sends a message in an expert chat or starts an expert workflow run (`kind: workflow_run`). | `expert_id`, `kind` |
| schedule_agent_run / schedule_autopilot_run / schedule_expert_run | `schedule_created` | Any schedule is registered, from any surface. | `target`: `agent` / `autopilot` / `expert`, `cron`, `is_recurring`, `schedule_id` |
| schedule_agent_ran / schedule_autopilot_ran / schedule_expert_ran | `schedule_fired` | A schedule produced work. | `target`, `schedule_id`, `graph_exec_id` or `chat_session_id` |
| (trigger) | `trigger_fired` | A webhook produced a run. | `webhook_id`, `graph_exec_id`, `target` |
| agent_fail | `agent_run_finished` with `status: failed` | A run reaches FAILED. | `via`, `failure_reason`, `expert_id` |
| — | `agent_run_finished` with `status: completed` | A run reaches COMPLETED. | `via`, `cost_cents`, `duration_seconds` |
| — | `expert_hired` | A user hires an expert from a template, from any surface, for themselves or for a team. | `expert_id`, `template_id`, `surface`, `for_team` |
| — | `integration_connected` | A user connects a credential: by OAuth, by pasting a key, with a Google or Microsoft sign-in (`method: sign_in`), to an MCP server, or through the external API (`surface: api`). | `provider`, `credential_type`, `method`, `surface`, `mcp_server_host` |
| — | `credential_oauth_started` | The backend issues an OAuth login URL (`GET /api/integrations/{provider}/login`). Not Codex, which signs in with a device login. | `provider` |
| — | `credential_oauth_exchange_failed` | `POST /api/integrations/{provider}/callback` returns an error, on any path. Not Codex. | `provider`, `status_code` (unset for an unexpected error), `failure_class`, `detail` (error message or class, secrets removed, at most 200 characters) |
| agent_idle, stale account | *(not events)* | Computed states, see `agent_health` and `user_lifecycle`. | — |

`credential_oauth_started`, `integration_connected` (`method: oauth`) and
`credential_oauth_exchange_failed` give started / connected / failed per
provider, for the Connect flow: leave out `surface: api` and `provider: mcp`,
whose OAuth sends neither of the other two. They are sent by the backend so
they are not held back by the browser's analytics consent. `failure_class`
says where the callback failed:

| `failure_class` | Status | Cause |
| --- | --- | --- |
| `invalid_state` | 400 | State token missing, expired, or issued for another provider. |
| `provider_unavailable` | 400 / 404 / 500 / 501 | No OAuth handler for the provider, or its client id and secret are not set. |
| `token_exchange` | 400 | The provider rejected the code, or the exchange raised. |
| `credential_merge` | 400 | The new token could not be stored on an existing credential (username or provider mismatch, managed or system credential). |

An unexpected error (not an HTTP error we raise, e.g. a database error) keeps
the class of the step it happened in, with only the exception class as
`detail` and no `status_code`: the app's exception handlers pick the response
status later (`ValueError` is a 400, for example).

A granted scope set narrower than the one requested is not a callback
failure: the credential is stored and `integration_connected` fires.

The event names follow the product analytics plan; the chat events
(`chat_tool_called`, `chat_outcome`, ...) and billing events (`topup_completed`,
`trial_*`, `subscription_*`, ...) are listed there too. Every PostHog event, its sender, its properties and whether it is live,
planned or removed is listed in the [PostHog Tracking Plan](tracking-plan.md).

## SQL views (Looker)

New or extended in this change. Existing views (`retention_login_*`,
`retention_execution_*`, `users_activities`, `platform_cost_log`, ...) are
untouched.

| View | Grain | Answers |
| --- | --- | --- |
| `graph_execution` (extended) | one row per agent run | Now also `triggerSource`, `triggerRef`, `expertId`, `failureReason`, `isDryRun`, `isSubgraphRun`. |
| `chat_turn` | one row per human chat message | Autopilot vs expert usage; the SQL twin of `chat_message_sent`. |
| `user_task_daily` | user × day | How many tasks people run, by surface and by how they started; failures; our cost; credits charged; logins. |
| `user_lifecycle` | one row per user | First/last activity per surface, first-two-weeks behaviour, cost and revenue, and the labels `activated`, `stale_*`, `churned_30d`, `never_activated_30d`. The feature table for churn analysis. |
| `user_lifecycle_funnel_weekly` | signup-week cohort | Signup → onboarded → first task in 7d → activated in 14d → schedule / expert / purchase → retained at week 4. |
| `retention_task_weekly` | cohort × lifetime week | Retention where "active" means any human task on any surface. |
| `unit_economics_monthly` | user × month | Cost to us per user per month, per task and per active day; credits charged; gross margin; by tier. |
| `agent_health` | user × library agent | Idle, never-run and failing agents. |
| `experiment_assignment` | user × experiment | The arm each user saw; join on `user_id` to split anything else by variant. |
| `user_attribution` | one row per user | Where the user came from: shared anonymous id, PostHog device id, DataFast visitor id, first landing page, UTM tags, signup method. Join to `user_lifecycle` for activation by channel. |

Apply them to a database with:

```bash
cd autogpt_platform/backend
poetry run analytics-views
```

Then add each new view as a data source in Looker Studio (the header of every
`.sql` file documents its columns and example queries). `triggerSource` is
NULL on runs created before September 2026; the views expose those as
`agent_runs_untagged` and count them as human tasks.

## One identity across PostHog and the database

The analytics and flag tools used to disagree about who a visitor is.
LaunchDarkly, the flag vendor until October 2026, only knew a user after
login (every logged-out visitor shared the literal key `anonymous`, so it
could not bucket pre-signup at all), while PostHog minted
its own anonymous id and merged it into the user id at identify. Nothing
tied a pre-signup arm to a post-signup person, and nothing tied either to
the DataFast visitor that marketing sees.

Now the frontend owns one first-party anonymous id
(`src/services/analytics/anonymous-id.ts`, stored in localStorage, adopting
an existing PostHog device id when there is one) and hands it to everything:

- **PostHog** is bootstrapped with it as the anonymous distinct id, so
  `identify(user.id)` merges it into the person as usual.
- **Feature flags** (PostHog, read through the backend) bucket a signed-out
  visitor who allowed analytics by their PostHog id; see
  [Feature flags](feature-flags.md).
- **The database** stores it on the user at first login (`UserAttribution`,
  reported by the browser to `POST /api/analytics/attribution`) together
  with the PostHog device id, the DataFast visitor and session ids (from the
  request headers the frontend already sends), the first landing page, UTM
  tags and the signup method. `analytics.user_attribution` exposes it.

Rule of thumb: **PostHog gates and measures, the database joins.**
Signed-in flag reads are keyed by user id, so bucket pre-login experiments on
the client.

## Running an experiment

1. Create a **multivariate feature flag** in PostHog with the arm keys you want
   (`control`, `variant-a`, `variant-b`, ...) and make it an experiment there.
   The backend buckets users from PostHog's flag definitions, which it loads
   only with `POSTHOG_SECRET_KEY`; without it nobody is enrolled.
2. Add the flag's key to `Experiment` in `backend/data/experiments.py` and run
   `pnpm generate:api`, so the frontend gets it as a generated enum.
3. In the frontend, read it through `useExperiment(Experiment.YOUR_KEY)` from
   `src/services/experiments/useExperiment.ts`. It returns `{ variant, isResolved, isError }`:
   render the control experience until `isResolved`, and do not fire one-shot
   side effects before then, or a late variant is mis-recorded as control.
   `isError` says the read failed, which is not "not enrolled". Pass
   `{ enabled: false }` to hold the read until it is wanted: reading the arm
   enrols the user.
   The hook reads `GET /api/experiments/assignments/{experiment}`, which returns
   the user's stored arm, or buckets the signed-in user by id and stores that
   arm; the **first** arm stored is kept. `variant` is `null` while the user is
   not enrolled or not signed in. The browser reports the exposure to PostHog
   itself, once the visitor allows analytics.
4. Backend-decided experiments can call
   `backend.data.experiments.record_assignment(user_id, key, variant, source="backend")`.
5. Read results in PostHog (exposure + the activation events above as goals),
   and in Looker by joining `analytics.experiment_assignment` to
   `user_lifecycle`, `user_task_daily` or `unit_economics_monthly`.

The onboarding paywall experiment (`subscription-pricing-page-initial-state`)
was removed in December 2026. Its stored assignments stay in
`ExperimentAssignment` for past analysis.

The onboarding interview experiment (`onboarding-interview-experiment`, arms
`control` for the brain dump and `interview` for the interview with Otto) is
read by both sides. Only people the `onboarding-interview` flag lets have the
interview are enrolled, since the arm is read once that flag is on: they get
the interview on the `interview` arm or when not enrolled, and the brain dump
on any other arm. The wizard reads the arm with
`useExperiment(experiment, { enabled })`, held until the flag answers, and
every interview and call route checks it through
`onboarding_dump.interview.interview_enabled`. The arm decides only who
starts an interview: someone who already has one, typed or as a call, keeps
it while the flag is on, whatever arm a later read gives them. Two places record what each
person actually got and did:

- `UserOnboarding.replyStepShown` (`interview` or `brain_dump`) and
  `replyStepShownAt`: the reply step the wizard showed when the person first
  reached it, set once from the wizard's own progress save. The write that
  sets it also sets the PostHog person property `onboarding_reply_step` to
  the same value (`product_analytics.set_onboarding_reply_step`), best-effort,
  so PostHog can split by it where consent-gated browser events miss people.
- `OnboardingInterviewTake`: one row per take, a typed interview or a voice
  call that went live, with when it started and ended, why it ended
  (`otto`, `turn_cap`, `clock`, `spend_cap`, `user_done`, `hangup`, `scope`,
  `idle`, `cut_off`, `superseded` or `other`; null while under way or
  abandoned), how many answers the person gave and their words in total and
  per answer, whether a first task was agreed, and whether they confirmed the
  profile card unchanged or edited. Counts only: no text of what was said.

## Deploying this change

1. Run the migrations `20260902120000_add_execution_trigger_source` (adds
   `AgentGraphExecution.triggerSource` / `triggerRef`),
   `20260902120100_add_experiment_assignment` (the `ExperimentAssignment`
   table) and `20260902120200_add_user_attribution` (the `UserAttribution`
   table). Existing `analytics.*` views are unaffected: no column they select
   from changes type.
2. Deploy the backend. From that moment every run row carries its trigger and
   every activation event flows to PostHog.
3. Nick Tindle runs `poetry run analytics-views` against production right
   after the deploy that carries this change, before any Looker source is
   added. Before that, on staging: `EXPLAIN (ANALYZE, BUFFERS)` on
   `user_lifecycle`, `user_lifecycle_funnel_weekly`, `experiment_assignment`
   and `user_attribution`. `user_lifecycle` has no date bound (it is a
   per-user lifetime table), so every refresh aggregates the full history of
   `AgentGraphExecution`, `ChatMessage`, `PlatformCostLog` and
   `CreditTransaction`; if staging shows that hurting, the follow-up is a
   nightly-refreshed materialized view (a `generate_views.py` change), not a
   Looker source on the live view. Then wire the new views into Looker Studio.
4. Confirm in PostHog that `agent_run_started`, `chat_message_sent`,
   `schedule_created` and `agent_run_finished` are arriving with
   `source = platform`.

## The questions GTM will ask next

The list GTM gave us is the first layer. These are the questions that follow
once they see the data, with where the answer already lives or what is still
missing.

**Activation**

- *Which first action predicts retention: an agent run, an Autopilot chat, an
  expert, or a schedule?* — `user_lifecycle` has the first-time timestamps
  and early counts per surface; group by the earliest one and compare
  `churned_30d`.
- *How long from signup to first task, and where do people stall?* —
  `hours_to_first_task` plus the onboarding funnel view; combine with PostHog
  session replay on users with `never_activated_30d`.
- *Does connecting an integration change activation?* —
  `integrations_connected_total` and `first_integration_connected_at` in
  `user_lifecycle` (from `IntegrationCredential`), `connected_integration` in
  the funnel, and the `integration_connected` event in PostHog.
- *Which marketing channel brings activated users?* — join
  `user_attribution` (UTM tags, referrer, landing page, DataFast visitor id)
  to `user_lifecycle`. For channels only DataFast knows, export DataFast by
  visitor id and join on `datafast_visitor_id`.

**Retention and churn**

- *Are we retaining people, or just their schedules?* — `retention_task_weekly`
  (people) next to `retention_execution_weekly` (all runs incl. automated).
- *Which early behaviours separate churned from retained users?* — the
  example query on `user_lifecycle`; the next step is a proper model, which
  needs the same table exported to a notebook.
- *Who is about to churn?* — `stale_14d` users with `tasks_28d` dropping vs
  their prior 28 days; `agent_health.idle_7d` and `failing` are the earliest
  per-agent signals. **Gap**: a weekly "at-risk" list is a view away, but
  acting on it (email, in-product nudge) needs the alerts pipeline.
- *Do failures cause churn?* — `agent_runs_failed_total` and
  `agent_runs_no_credits_total` in `user_lifecycle`; `failure_reason` in
  `graph_execution`. Insufficient balance is already separated because it is
  a pricing problem, not a product problem.

**Cost and pricing**

- *What will a free trial with card on file cost us?* —
  `unit_economics_monthly` by tier and by month-of-life; the
  `PERCENTILE_CONT` example shows the tail, which is what a trial cap must
  cover.
- *Cost per task by surface and model?* — split exists by surface in
  `user_task_daily`; per-model cost is in `platform_cost_log`. **Gap**: chat
  turns are not linked to the exact cost rows (copilot cost rows carry the
  session id in `graphExecId`), so cost per *turn* is an average, not exact.
- *Gross margin per user and per tier?* — `gross_margin_usd` in
  `unit_economics_monthly`, with the caveat that credits are prepaid.
- *How much do we spend on users who never come back?* — join
  `unit_economics_monthly` to `user_lifecycle.churned_30d`.
- *Background cost (dream/memory passes) as a share of total?* —
  `background_cost_usd` in `user_task_daily` and `unit_economics_monthly`.

**Experiments**

- *Did the pricing-page arm change activation or retention, not just
  conversion?* — `experiment_assignment` joined to `user_lifecycle`.
- *Can we A/B backend behaviour (model routing, default expert, prompt)?* —
  yes via `record_assignment(source="backend")`; the PostHog flag is the
  gate, PostHog and the assignment table hold the arm.
- *Where do arms come from?* — PostHog only. LaunchDarkly was removed
  (SECRT-2708); assignment rows recorded with `source="launchdarkly"` before
  then stay readable.

**Experts and schedules**

- *Do hired experts get used after day one?* — `expert_turns_total`,
  `expert_workflow_runs_total`, `experts_active` in `user_lifecycle`;
  `expert_hired` event in PostHog for the funnel.
- *How many schedules are created and then silently stop?* — creations are in
  `ActivityEvent`, fires are in `graph_execution.triggerSource = 'schedule'`.
  **Gap**: schedules live only in the APScheduler job store, so there is no
  durable schedule row to join pauses and deletions to; a `Schedule` table
  would make schedule health first-class.

**Operational gaps to close next**

- No `lastActiveAt` on `User`; `user_lifecycle` derives it, which is fine for
  dashboards but not for real-time gating.
- Frontend PostHog is not bootstrapped with flags, so experiment variants
  resolve after first paint. `useExperiment.isResolved` papers over this;
  server-side bootstrap would remove the delay.
- DataFast only sees visitors who gave analytics consent, so it undercounts
  relative to the server-side events. Use the server-side numbers as truth
  and DataFast for channel attribution only.
