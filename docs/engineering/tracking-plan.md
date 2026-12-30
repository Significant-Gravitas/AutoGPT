# PostHog Tracking Plan

The single list of PostHog events: for every user action, one event name, one
sender and one set of properties. [Activation Metrics & Experiments](activation-metrics.md)
explains how PostHog fits next to the SQL views, Looker and
DataFast; this page is the event contract.

PostHog is the only place for what people do in the app. DataFast gets no
in-app events (SECRT-2718): it keeps its script for visits and marketing
attribution, the `/tour` goals (including `tour_cta_click` with
`surface: marketplace` from the logged-out marketplace sidebar, which shares
the tour's tracking), the server-side `signup` goal
(`datafast-server.ts`), and the DataFast visitor and session ids that ride
along to the backend (`X-Datafast-*` headers) and into Stripe Checkout
metadata, so purchases are attributed to the channel that brought the visitor.

Event names follow the product analytics plan, *Every Second Counts* (owner:
Toran), section "What we will record". Where that plan names an event for an
action, this list uses its name; [Differences from the analytics plan](#differences-from-the-analytics-plan)
lists what is not aligned yet.

In code the names live in two modules. Browser call sites may still pass a
literal (`trackBrainDump("brain_dump_started")`), which is type-checked
against these modules, and backend funnel `data_index` keys embed the name
too (`briefing_generated:<id>`, `briefing_delivered:<id>`). A
rename therefore has to search for the old string, not just edit the modules:

| Sender | Module | Pin test |
| --- | --- | --- |
| Backend | `autogpt_platform/backend/backend/util/posthog_events.py` (`PostHogEvent`, `PlannedPostHogEvent`) | `posthog_events_test.py` |
| Browser | `autogpt_platform/frontend/src/services/analytics/posthog-events.ts` (`PostHogEvent` and its groups, `PlannedPostHogEvent`) | `__tests__/posthog-events.test.ts` |

## Rules

### Naming

- **Use the analytics plan's name.** When the plan names an event for an
  action, that is the name, even if we used to send something else.
- Otherwise the name is `object_action`, snake_case, action in the past
  tense: `signup_completed`, `checkout_started`, `paywall_viewed`.
- Chat (Autopilot) events start with `chat_`, never `copilot_`. The trial
  lifecycle is `trial_*`.
- **Rename once, then never again.** PostHog stores the raw string, so a
  rename empties every insight, funnel and cohort built on the old name, and
  past events cannot be backfilled. The live names that differed from the
  plan were renamed together in SECRT-2722 (see [Renamed](#renamed)); the
  pin tests reserve the old names and fail on any change to a live one.
- Put a new name in `PlannedPostHogEvent` when it is agreed, and move it into
  the live list in the change that starts sending it.

### Who sends it

- **Outcomes are sent by the backend**: something was created, charged, run,
  hired or delivered. The backend sees every path (web, API, copilot, Slack,
  Telegram, webhooks), cannot be blocked by an ad blocker, and is what the
  `analytics.*` SQL views count.
- **Interactions are sent by the browser**: views, clicks, dismissals and
  client-side timings that the backend never sees. The mobile app sends its
  own, with the same names, once the user allows it.
- One action has **one** event. Where two emitters describe the same action,
  the backend event survives and the other stops being sent (see
  [Removed](#removed)).

### Base properties

Every event must carry:

| Property | Value |
| --- | --- |
| `environment` | `settings.config.app_env` on the backend (`local`, `dev`, `prod`), the matching app environment in the browser. |
| `source` | Which emitter sent it: `chat_copilot` (the events `copilot/tracking.py` captures itself; `chat_message_sent` goes through `product_analytics` and is `platform`), `mcp_server` (the MCP server's events, see [MCP server](#mcp-server)), `platform` (every other backend emitter), `web` (the browser), `mobile` (the mobile app), `website` (the marketing site, see [Marketing site](#marketing-site)). |
| `revision` | The deployed build's git sha, which Sentry reports as its release: `SENTRY_RELEASE` on the backend, the build's commit in the browser (`SENTRY_RELEASE`, else Vercel's `VERCEL_GIT_COMMIT_SHA`). Left out of a build that has none, such as a local one, and from `$ai_generation` (below). The mobile app sends none; it sends `app_version` instead (below). |

Every backend event goes through `capture()` or `capture_anonymous()` in
`backend/util/posthog_client.py`, which apply `environment` and `source`
last, so a caller cannot overwrite them. `revision` is a super property of
every backend PostHog client instead (`revision_properties()`), so the flag
client's `$feature_flag_called` carries it too. AutoPilot's `$ai_generation`
is the exception: OpenRouter builds it from the request rather than through
our client, so it carries no `revision`; the build arrives as
`metadata_revision` from `trace.revision` instead. AutoPilot's `$ai_trace` and
`$ai_span` go through `capture()`, so they carry `revision`. The MCP server's
`$mcp_*` events don't go through `capture()` either: PostHog's MCP Analytics
SDK sends them on a client of the server's own, which sets all three base
properties itself (see [MCP server](#mcp-server)). The
browser registers all three once as PostHog super properties
(`src/services/analytics/posthog-base-properties.ts`), again after `reset()`
at logout; a Vercel preview reports `environment: preview`, while the dev
deployment, which is Vercel's `staging` custom environment rather than a
preview, reports `environment: dev`.

The mobile app (`autogpt_platform/mobile-app`, `src/lib/analytics/`) registers
`environment` (`prod`, `dev` or `local`, from the build's
`EXPO_PUBLIC_SENTRY_ENVIRONMENT`), `source: mobile` and `app_version` (the
app's version, as in the stores) the same way, again after `reset()` at
sign-out. It sends no `revision`: an over-the-air update changes the code
without a new version, and `app_version` is what the release is known by.

`source` is reserved for the emitter. The events that used it for
something else now use `hire_started.surface`,
`workflow_installed_on_expert.workflow_source` and, for the four
`first_run_tour_*` events, `opened_from`; `plan_viewed` and
`expert_thread_created` use `plan_source` and `thread_source`.

### Identity

- **`distinct_id` is the platform user id** for every backend event, the same
  id the browser passes to `posthog.identify(user.id)`, so both halves land
  on one person. The anonymous [Account deletion](#account-deletion) and
  [Chat bot workspaces](#chat-bot-workspaces) events are the only exceptions
  (see **No synthetic ids** below).
- **Before login the browser uses the first-party anonymous id**
  (`src/services/analytics/anonymous-id.ts`), passed to `posthog.init` as the
  bootstrap `distinctID`. `identify` merges it into the user at login, and
  `resetAnalyticsIdentity` mints a fresh one at logout.
- **The browser waits for analytics consent** (Cookiebot,
  `src/providers/posthog/posthog-consent.ts`). PostHog starts opted out:
  without consent, browser events are dropped, `identify` is not called and
  the anonymous id lasts only for the page load. Backend events do not
  depend on it.
- **The mobile app asks for consent in the app.** Home asks once after
  sign-in ("Share usage data" or "Not now"), and Settings changes the answer.
  Until the user allows it the app makes no PostHog client and sends nothing,
  `identify` included; after "Not now" it sends nothing either. The answer
  belongs to the phone, so it outlasts a sign-out. Both saved copies must
  allow sharing before launch tracking starts. Either copy can record a
  decline. The app sends only
  interactions (`$screen` with the route, never an id in it, and the
  [Engagement](#engagement) events marked as sent by the app): no lifecycle
  events, autocapture, session replay or error tracking.
- **No synthetic ids.** A backend event with no user is dropped
  (`posthog_client.capture` does it for every emitter), since a made-up id
  creates a person nobody can merge. The one exception is an event that must
  not be linked to anyone ([Account deletion](#account-deletion),
  [Chat bot workspaces](#chat-bot-workspaces)):
  `posthog_client.capture_anonymous` sends it with a fresh random id and
  `$process_person_profile: false`, so PostHog creates no person for it.
- **No email or name in event properties.** Identify ids only. The email and
  display name are person properties set by `identify` and nowhere else.
  (`expert_hired.name` is the expert's display name, not a person's.)

### Our own team and impersonation

Our team's clicks and an admin acting as a user would otherwise skew every
chart, funnel and experiment, so both are marked and a project filter leaves
them out (SECRT-2728):

- **`is_internal`** is a person property: true for an admin (Better Auth role
  `admin`) or an `@agpt.co` email, false for everyone else. The backend sets
  it at signup with the other account properties, and again whenever an
  internal account signs in (`POST /api/auth/user`), so someone made an admin
  later is flagged from their next sign-in. `poetry run cli
  posthog-audience-backfill` sets it on earlier accounts. Someone who stops
  being an admin keeps it until that backfill runs again.
- **`impersonated`** is an event property, true on every event an admin
  caused while acting as a user (`X-Act-As-User-Id`). The backend sets it in
  `posthog_client.capture` for every event a request sends with that header
  (`api/middleware/analytics.py`) and every event of a chat turn such an admin
  started; the AutoPilot events above carry it too. The browser stays the
  admin's while impersonating, so its events land on the admin's person; a
  PostHog `before_send` hook adds `impersonated` and `impersonated_user_id`
  to them (`src/services/analytics/posthog-request-context.ts`).
- **An admin acting as a user never changes the user's person.** The backend
  drops `$set_person_properties` while impersonated (the onboarding role, the
  checkout properties, the tier a sign-in sets). The lifecycle sync still
  runs, since it mirrors the stored trial, tier and Stripe state rather than
  the admin's action.
- **Session.** With analytics consent, and not while impersonating, the
  browser sends its PostHog session id as `X-PostHog-Session-Id` on API
  requests (`customMutator` through the proxy, and the chat's direct
  requests), and the backend adds it
  as `$session_id` to the events that request sends, so they join the
  browser's session and its replay. Events sent later by the executor, the
  scheduler or a webhook have no session.

The project's "Filter out internal and test users" setting (PostHog project
settings, Product analytics) holds the filter, applied to every insight that
has "Filter out internal and test users" on:

- person property `is_internal` is not `true`;
- event property `impersonated` is not `true`.

## What counts as a task

The `analytics.*` views (`user_task_daily`, `user_lifecycle`,
`retention_task_weekly`, `unit_economics_monthly`) define a task as a unit of
work a person asked for now:

- a top-level, non-dry-run agent run whose `triggerSource` is `manual` or
  `api` (or NULL, for rows older than the column), expert workflow runs
  included; **or**
- a `user` message in an Autopilot or expert chat whose session origin is not
  `automation` and whose kind is not `dream`.

A run the copilot started (`triggerSource = copilot`) is **not** a second
task: the chat turn that asked for it already counts. `agent_run_started` does fire
for copilot-started runs (with `trigger: copilot`), because it measures
human-initiated runs, not tasks. `user_lifecycle.agent_runs_human_total` is
its SQL twin and includes copilot runs too.

The same definition as a PostHog filter:

```sql
event IN ('agent_run_started', 'chat_message_sent')
AND coalesce(properties.via, '') != 'copilot'
```

In the insight UI: events `agent_run_started` and `chat_message_sent`,
filtered by `via` "is not" `copilot`. Chat turns carry no `via`, so
the filter must keep events where it is unset. The emitters already leave
out dry runs, sub-graph runs, schedule and webhook runs, and automation-origin
turns.

Automated work is measured separately: `schedule_fired` and `trigger_fired`.

The `expert_task_*` events (see [Tasks](#tasks)) are something else: the
record the Tasks feature keeps of a piece of work an Expert or Otto carries
on with. They are not this unit and are not counted in it.

## Status legend

| Status | Meaning |
| --- | --- |
| `live` | Sent today under this name. Keep it. |
| `add` | Not sent yet; the name is in `PlannedPostHogEvent` until the change that starts sending it. |

Events that are no longer sent are listed under [Removed](#removed), with
what replaced them.

## Acquisition

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `$pageview` | browser | live | `$current_url` | A route or query string changes (`PostHogPageViewTracker`). |
| `tour_started` | browser | live | — | The public `/tour` page is opened (once per tab). |
| `tour_scenario_started` | browser | live | `scenario` | A tour scenario starts playing. |
| `tour_scenario_completed` | browser | live | `scenario` | A tour scenario reaches its end. |
| `tour_cta_clicked` | browser | live | `label` (`free-trial`, `signup`, `pricing`, `another-scenario`, `self-host`, `share`), `placement` where the CTA has one, `surface` (`tour`, `marketplace`) on sidebar-card clicks | A tour or logged-out marketplace call to action is clicked. |
| `marketing_opted_out` | browser | live | `surface` (`signup`) | Someone refuses marketing email in the app. `signup`: "opt out" is clicked in the legal line under the signup buttons (not "Undo"); nothing else is sent, since there is no user yet, so it only gives the opt-out rate. The refusal itself is stored on the user (`marketingOptOutAt`). |
| `signup_completed` | backend | live | `signup_method` (the auth provider, e.g. `email`, `google`: from the user's first Better Auth account row, where `credential` is reported as `email`, else from a Supabase token's `app_metadata.provider`; omitted when neither has it) | The user row is created (`data/user.py`), whichever request creates it. |

Sidebar CTA clicks retain the tour event names for compatibility. Filter
`surface` to distinguish the marketplace from the tour; older sidebar events
do not carry this property. For tour-only sidebar reports after deployment,
require `surface = tour`. The signup CTA uses `free-trial` in cloud mode and
`signup` on self-hosted installations, where creating an account starts no trial.

The tour funnel also goes to DataFast (`tour_start`, `tour_scenario_start`,
`tour_scenario_complete`, `tour_cta_click`); the PostHog events mirror it with
the same properties and nothing identifying in them: `/tour` is public and
pre-signup, so they land on the visitor's anonymous id. Both need analytics
consent, on `/tour` like everywhere else, but they still count differently:
PostHog holds an event until the visitor's answer arrives, while DataFast drops
any event fired before consent is known. So the DataFast tour funnel misses
mount-time steps (`tour_start`, the first `tour_scenario_start`) on a first
visit where the answer arrives only after the page loads; `tour_start` is
retried on the next tour visit in that session.

## Marketing site

The marketing site, `agpt.co` (repo `Significant-Gravitas/autogpt-marketing-site`),
sends to the same PostHog project as the app, so one funnel runs from a
website visit to a paid account (SECRT-2769). Its code is
`lib/posthog/posthog.ts` and `lib/posthog/goals.ts` there.

- **Consent.** The site asks through Cookiebot too, but Cookiebot keeps one
  answer per domain, so a visitor answers once on `agpt.co` and once on
  `platform.agpt.co`. The site downloads and starts `posthog-js` only once its
  answer allows analytics; before that nothing reaches PostHog, not even
  `/flags`.
- **Settings.** The app's: opted out by default, `localStorage+cookie`
  persistence with consent, autocapture and page leave, no session replay, and
  the same-origin relay at `/relay/pnosthog`.
- **Base properties.** `environment` (`prod`, `preview`, `local`, from
  Vercel), `source: website`, and `revision` (the commit) where the build has
  one.

| Event | Fires when |
| --- | --- |
| `$pageview` | A route or query string changes, and once more when consent arrives, so the landing page counts. |
| `$pageleave`, `$autocapture` | As in the app. |
| `section_viewed` | A section marked for DataFast's scroll goals comes on screen: as soon as any of it shows, and again after it left the screen and comes back. `section` is the part after `scroll_to_` (e.g. `faq`). |
| DataFast goals | Every DataFast goal is also sent to PostHog under an `object_action`, past-tense name, with the same parameters (`data-fast-goal-*` attributes, hyphens turned into underscores, or the properties passed from code, such as `pricing_billing_toggled.billing`). |

The goal names (`POSTHOG_GOAL_EVENTS` on the site, where a test fails for a
goal without one):

| DataFast goal | PostHog event |
| --- | --- |
| `demo_tour_click` | `demo_tour_clicked` |
| `demo_video_play` | `demo_video_played` |
| `demo_video_sound` | `demo_video_sound_toggled` |
| `get_started_click` | `get_started_clicked` |
| `github_selfhost_click` | `github_selfhost_clicked` |
| `github_stars_click` | `github_stars_clicked` |
| `hero_prompt_chip_click` | `hero_prompt_chip_clicked` |
| `hero_prompt_focus` | `hero_prompt_focused` |
| `hero_prompt_submit` | `hero_prompt_submitted` |
| `marketplace_agent_click` | `marketplace_agent_clicked` |
| `marketplace_browse_click` | `marketplace_browse_clicked` |
| `nav_product_click` | `nav_product_clicked` |
| `press_source_click` | `press_source_clicked` |
| `pricing_billing_toggle` | `pricing_billing_toggled` |
| `pricing_click` | `pricing_clicked` |
| `pricing_plan_cta_click` | `pricing_plan_cta_clicked` |
| `product_demo_interact` | `product_demo_interacted` |
| `product_video_play` | `product_video_played` |
| `see_it_in_action_click` | `see_it_in_action_clicked` |
| `signin_click` | `signin_clicked` |
| `testimonial_source_click` | `testimonial_source_clicked` |
| `usecase_cta_click` | `usecase_cta_clicked` |
| `watch_demo_click` | `watch_demo_clicked` |

These names follow the [naming rules](#naming) and are never renamed. They
live in the site's repo, not in `posthog-events.ts`.

### Hand-over to the app

The site keeps PostHog's state in the `ph_<project key>_posthog` cookie on
`.agpt.co`, which `platform.agpt.co` can read. It carries `$device_id`. The
app adopts that id as the visitor's anonymous id, so `identify()` at signup
merges the website pageviews into the new user:

- **While the app's answer is pending,** the app leaves the cookie (and its
  own stored identity) alone and runs PostHog on an in-memory id. Only an
  answer without analytics deletes them, the shared cookie included; the site
  does the same on its side. If Cookiebot asks again after PostHog started
  with an earlier grant, PostHog stops capturing (so it writes nothing until
  the visitor answers) but keeps its storage, the shared cookie included; a
  grant resumes it on the same id.
- **On a grant,** during the page or from an earlier answer, the visitor's
  anonymous id is, in order: the app's own `agpt_anonymous_id`; else the
  device id in the app's own PostHog storage; else the cookie's `$device_id`;
  else the page's in-memory id (`src/services/analytics/anonymous-id.ts`).
  Both device ids are read before PostHog rewrites them. If PostHog started
  on the in-memory id, it moves onto the adopted one without a reload
  (`src/providers/posthog/posthog-consent.ts`).
- **Returning app visitors keep their own id.** A browser that already has
  `agpt_anonymous_id` from an earlier visit with consent keeps it, so
  website visits made under another id do not merge into the account.
- **Only a new visitor or a new account takes the website's id.** The
  cookie's `$device_id` is adopted only when nobody is signed in, or the
  account was created in this browser (the `agpt_account_created` signup flag,
  as seen while signed in on that page: the ads signup conversion clears it).
  An older account signed in on a browser someone else used on agpt.co keeps
  the in-memory id, so `identify()` doesn't merge that person's website visits
  into it. Until the auth store knows the session (after its fallback
  validation; an auth error leaves it unknown for the page), the choice
  waits: PostHog stays opted out and in memory, events
  are held, and nothing is stored. The id then settles, PostHog moves onto it
  and starts, before `identify()`.
- **Logout and account switches forget the shared cookie** when analytics is
  not allowed (declined or still pending): PostHog then runs in memory, so its
  `reset()` would leave the previous person's id there for the next account.
- **The backend gets the id PostHog ends up with.** The attribution report
  (`useReportAttribution`, the `anonymous_id` and `posthog_distinct_id` on
  `UserAttribution`) waits while the answer is pending, then sends the adopted
  id on a grant, or the in-memory id (and no PostHog id) on a decline. It
  goes at once without a Cookiebot domain group, and when uc.js still hasn't
  arrived 10 seconds after the page loaded (blocked). A visitor who never
  answers is reported on the first later page where they do.

## Onboarding and activation

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `onboarding_step_viewed` | browser | live | `step` (`access`, `team`, `autopilot`, `role`, `pain_points`, `interview`, `subscription`, `connect`, `connect_tools`, `preparing`) | A wizard step is shown (once per tab). `interview` is Otto's interview, which takes `pain_points`' place for accounts in the `onboarding-interview` flag that are not on the brain dump arm (`control`) of the `onboarding-interview-experiment` experiment, so a funnel over that step counts both. `access` offers an account that signed up with Microsoft its Microsoft 365 connection; other accounts never see it. `subscription` is the plan step (Otto's plan beside the trial), with or without a paywall; with one it also sends `paywall_viewed`. `connect_tools` runs strictly after paywall confirmation (or after the standalone plan when no paywall is configured) and lets the user connect recommended and inbox-detected tools before `preparing`. The order varies: `access` comes first by default, straight after `subscription` when payments are on, and wherever the `onboarding-step-order` flag puts it. The flag can move the other steps too, and only `connect_tools` and `preparing` stay pinned at the end, so a funnel over `step` must not assume one order. |
| `onboarding_completed` | backend | live | — | `ONBOARDING_COMPLETE` is first recorded for the user (`complete_onboarding_step`). |
| `brain_dump_started` | browser | live | `prompt_set` (the role's "Otto might ask" set) | Recording starts. |
| `brain_dump_completed` | browser | live | `input_mode`, `duration_secs` and `finalize_latency_ms` (voice) or `chars` (typed), `prompt_set`, `prompts_seen` (distinct live prompts shown), `follow_up` (only `true`, after the not-enough screen) | A dump was accepted and the wizard advances. `finalize_latency_ms` is the `finalizeBrainDump()` round trip, timed after the upload flush. |
| `brain_dump_canceled` | browser | live | — | Recording is cancelled. |
| `brain_dump_skipped` | browser | live | `prompt_set`, `prompts_seen`, `from` (only `insufficient`) | The step is skipped. `from: "insufficient"` when it was skipped on the not-enough screen. |
| `brain_dump_recovery_shown` | browser | live | `parts` | A saved partial recording is offered back. |
| `brain_dump_recovery_used` | browser | live | — | The saved recording is used. |
| `brain_dump_retry` | browser | live | `attempt` | A failed finalize is retried. |
| `brain_dump_restarted` | browser | live | `from` (only `insufficient`) | Recording starts over. `from: "insufficient"` for Talk on the not-enough screen; no properties otherwise. |
| `brain_dump_download` | browser | live | — | The recording is downloaded after a failure. |
| `brain_dump_permission_denied` | browser | live | — | Microphone permission is refused, on the first ask and again on each refused retry. |
| `brain_dump_mic_failed` | browser | live | `error_name` | The microphone fails to open, for any reason, a refused permission included. Sent again on each failed retry, so count people, not events. |
| `brain_dump_typed_fallback` | browser | live | `reason` (`chose_to_type`, `permission_denied`), `prompt_set`, `from` (only `insufficient`) | The user types instead of speaking. `permission_denied` is sent once per visit, however many retries are refused. `from: "insufficient"` for Write on the not-enough screen. |
| `brain_dump_insufficient_shown` | browser | live | `mode` (`voice`, `typed`), `error_code` (`insufficient_content`, `no_usable_speech`), `heard` (whether "You" showed any text), `reply_kind` (the kind of take Jev picked for what was said, such as `mic_check` or `wants_to_skip`, which shows that kind's line; `other` when none fit and `null` when there was no pick (no words, no key, a timeout, an error or an unsure pick), both of which show the default line), `prompt_set` | The not-enough screen ("Otto replies") shows after the quality gate rejects a take, voice or typed. Voice rejects also send `transcription_failed` as before. |
| `brain_dump_prompt_advanced` | browser | live | `via` (`auto`, `click`), `screen` (`rest`, `typing`, `recording`), `prompt_index`, `prompt_set` | The "Otto might ask" question moves on, by its timer (12 s at rest on narrow screens, 20 s typing, 15 s recording; not while the ideas are paused) or "Another question". Not sent for the first question. |
| `brain_dump_permission_retried` | browser | live | `result` (`granted`, `denied`, `unavailable`), `via` (`retry_link`, `record_instead`, `permission_change`), `permission_state` (`prompt`, `granted`, `denied`, `unknown`) | After a refused microphone, the user asks for it again, or allows the site in its settings (`permission_change`). Sent before `brain_dump_started`. `result` is the browser's answer, not the take: `granted` with no `brain_dump_started` after it means the user had already sent their text, or left the step, while the prompt was open. |
| `interview_started` | browser | live | `mode` (`voice`, `text`); for a call: `mint_s`, `room_s`, `ready_s` (seconds from the microphone being granted to the call's start answering, the browser in the call's LiveKit room, and the relay's `ready`; the call starts on the click, so `mint_s` is 0 when its start had answered by the grant, and `room_s` is null when the relay was ready before the browser's join of the room settled); `echo_cancellation`, `noise_suppression`, `auto_gain_control` (what the browser applied to the microphone's track, null where it does not say) | A call on the onboarding interview step goes live (the relay's `ready`). The time from the person's click to Otto's first sound goes to Sentry, as the `voice.call.start` span, with `granted_s` for the microphone prompt. `text`: a typed start answered with an interview that is open, with `mode` alone; once per interview in a tab. |
| `interview_ended` | browser | live | `mode` (`voice`, `text`), `reason` (for a call, the relay's end reason: `finished`, `wall_clock`, `turn_cap`, `spend_cap`, `scope`, `user_hangup`, `idle`, `superseded`, `client_gone`, `vendor_error`, `room_error`, `server_restart`, `crashed`; or `type_instead`), `elapsed_s`, `turns` (Otto's turns heard, those before a rejoin included), and how Otto's speech fared in the call's LiveKit room on this page, from WebRTC's stats for his track read every 5 s: `concealed_share` (the share of his audio samples the browser made up for packets that never came while he spoke: concealed samples less those that filled silence, over samples received), `silent_concealed_share` (the share it filled while he was silent, which the browser also counts as concealment), `packets_lost`, `jitter_ms_max` and `rtt_ms_max` (the worst jitter and round trip read), each null when no stats were read | The relay ends the call (`ended`). A call the page lost is reported once the call's record says how it ended, with `elapsed_s` counted by the page up to the drop; if the person types instead before its words have an answer, it is reported then, with the end reason the record last gave (null when no read gave one). `type_instead`: the person chose to type during the call, which the page ends through the REST API. `text`: the typed interview that was open in the tab is first seen over, once per interview; `reason` is `user_done` when the person pressed "I'm done", else `closed`, and `turns` is how many times the person answered. None of a call's stats ride along. |
| `voice_interview_reconnected` | browser | live | `gap_s` | LiveKit gets a call's audio back after the network changed (the room's `Reconnected`). |
| `voice_interview_resumed` | browser | live | `gap_s` | A dropped call's control socket re-attaches with its ticket, or a call is rejoined after a reload (the relay's `resumed`). |
| `voice_interview_echo` | browser | live | `by` (`probe`: speech heard in the microphone while Otto's first turn played; `captions`: speech heard over Otto later in the call was his own words, judged when his next turn began) | The relay found Otto's voice coming back through the person's microphone (the relay's `duplex`), and stops listening while he is audible for the rest of the call. The server counts the same calls as `voice_interview_echo_total{by}`, and logs the probe's share on every call. The call screen says so for the rest of the call: "Otto can hear himself through your speakers, so he'll finish speaking before he listens. Headphones fix that." |
| `voice_interview_mic_denied` | browser | live | — | The browser refuses the microphone when the person starts or rejoins a call. The step then opens the typed interview. |
| `voice_interview_mic_failed` | browser | live | `error_name` (the browser error's `name`: `NotAllowedError`, `NotFoundError`, `NotReadableError`, …) | The microphone fails to open for a call, a rejoin, the microphone check, or a retry after a refusal, a denial included. Sent on every failure, so count people, not events. `voice_interview_mic_denied` is still sent for a denial. |
| `voice_interview_mic_check` | browser | live | `outcome` (`heard`: the person was heard and the call starts; `unheard`: nothing was heard in the check's 10 s; `cancelled`: the person left the check while it listened, by Cancel or Type instead; `refused`: the browser refused the microphone) | The microphone check before a call after one that heard nothing ends. A check that already said it heard nothing sends nothing more when the person leaves it. |
| `voice_interview_start_failed` | browser | live | `stage` (`room`: the browser could not join the call's LiveKit room, `why` `timeout` past 10 s, `refused` by LiveKit, or `failed` otherwise; `relay`: the relay ended the call before `ready`, `why` its end reason; `browser`: the browser cannot make a call, `why` `unsupported` when it cannot join a room, or `sdk` when the room's SDK did not load; `server`: the server refused to start the call, `why` `busy` (a limit), `spent` (the account's voice budget is used up), `unavailable` or `failed`, or `off` when voice is off for the person and the step opens typing without a word; `socket`: the call's control socket closed before `ready`, after the retries the relay asks for, `why` the close code, or `closed` when it names none) | A call that never went live. The step shows the choice again with a line saying so; for `room`, the page also ends the call through the REST API, which counts it on the server as `voice_interview_abandoned_starts_total`. That counter also counts a person who chooses to type while the call's room is still joining, which sends no `voice_interview_start_failed`. A start refused because a call holds the interview shows that call and sends nothing. |
| `ending_shown` | browser | live | `mode` (`voice`, `text`), `ending` (for a call: `team`: the call's words are the interview's, after a call that ran to its close (Otto's goodbye, a cap or the scope rule) or one the person finished; `lost`: the person hung up or the call was cut off, with its words kept and Meet your team, Call again and Type instead offered; `saved_before`: the latest call left no words to hand off (nothing heard, or nothing saved) while an earlier call's words still wait, with Meet your team (a finish of that earlier call), Call again and Type instead offered; `no_words`, `insufficient`, `retry`, `unsaved`, `missing`; always `team` for the typed interview) | An interview's ending shows. A call's, once its words have an answer, once per call and ending in a tab, so a reload does not send it again; every call's ending shows, `team` included, and waits for the person. The typed interview's, once the read of what it heard has answered, for an interview that was open in the tab, once per interview; not for one the step opened already over, nor after "I'm done", which goes straight on to the plan unless its finish fails. `interview_ended`'s `reason` tells a hang-up (`user_hangup`) from a call cut off. |
| `ending_action` | browser | live | `mode` (`voice`, `text`), `ending` (a call's ending, as in `ending_shown`; always `team` for the typed interview), `action` (`confirm`, `try_again`, `call_again`, `type_instead`, `skip`, `start_over`: the Start over choices opened, followed by a second event, `call_again` or `type_instead`, for the one picked; `without_changes`: the profile card's edits could not be saved and the person went on without them; `keep_going`: the person went back into the typed interview they ended with "I'm done") | The person takes a way on from an interview's ending. The typed interview sends only `start_over`, `call_again`, `type_instead`, `without_changes` and `keep_going`. After `keep_going` the same interview goes on, and its `interview_ended` and `ending_shown` are not sent a second time. Every ending waits for the person; nothing leads on by itself. Both typed layouts end on the profile card; while the interview runs, a screen narrower than 1024 px shows the coverage meter and a wider one the profile panel beside the chat. Each typed start names that layout, and the session's `onboarding_interview_ending` names the one on screen at the last start; nothing is assigned and no exposure is sent. `skip` is also sent as `interview_skipped`. `team_screen_reached` follows a way on that leads to the team. |
| `team_screen_reached` | browser | live | `mode` (`text`, `voice`), `path` (`A`, `B`) | The person leaves the interview for their team, on the path the hand-off's answer decided. Skip for now is not one of these. |
| `interview_mode_chosen` | browser | live | `mode` (`voice`, `text`) | The person picks how to do the interview: `voice` when Talk to Otto is pressed on the choice, at the press, before any microphone check or call start; `text` from Type instead on the choice or on the microphone check. Not sent when typing opens for any other reason: a choice to type remembered in the tab, a refused microphone, or a call the server cannot offer. |
| `interview_skipped` | browser | live | `mode` (`voice`, `text`: what was on the step), `from` (`choice`, `typed`, `ending`: a call's ending), `answered` (whether the person had answered Otto at least once: a typed answer, words a call in the tab heard, or a call's ending that says its words said too little) | Skip on the interview step. A skip from a call's ending also sends `ending_action` with `action: skip`, so count skips with this event alone. |
| `interview_start_failed` | browser | live | `mode` (`text`), `kind` (`busy`, `unavailable`, `failed`: what the step's message is chosen by) | A typed start fails, opening the interview or starting it over. Not sent when the start is refused because a call holds the interview; that call shows instead. |
| `interview_finish_failed` | browser | live | `mode` (`text`, `voice`), `kind` (`busy`, `failed`) | A finish of the interview gives up, typed or after a call, and the ending shows why. A finish refused because a call holds the interview shows that call and sends nothing. |
| `transcription_failed` | browser | live | `error_code`, `finalize_latency_ms` | Finalize returns a failure. |
| `welcome_dialog_closed` | browser | live | — | The first-landing intro ends (since SECRT-3149, the first-run walkthrough, finished or skipped). |
| `first_run_tour_shown` | browser | live | `opened_from` (`auto` after onboarding, `menu` from "Show me around") | The guided first run over the real sidebar opens. |
| `first_run_tour_step_viewed` | browser | live | `opened_from`, `step_id`, `step_index`, `target` (what it pointed at once that settled, about half a second: the sidebar item, also inside a phone's opened sidebar sheet; `menu` only where the item is not on screen; or null while the first tasks load) | A walkthrough step is shown, once per step per walkthrough (going Back and Next again does not repeat it). |
| `first_run_tour_completed` | browser | live | `opened_from`, `step_id`, `step_index`, `via` (`start_here`, `connect_tools`) | The last step's "Start here", or its "connect your tools first". |
| `first_run_tour_skipped` | browser | live | `opened_from`, `step_id`, `step_index`, `via` (null) | Skip tour, Close or Escape, at `step_id`. |
| `connect_tools_shown` | browser | live | `surface` (`onboarding_step`, `tour_dialog`), `conversation_pick_count`, `inbox_pick_count`, `already_connected_count`, `mail_provider` | The Connect your tools surface finishes loading its provider list and recommendations. |
| `connect_tools_provider_selected` | browser | live | `surface`, `provider_id`, `service_id`, `origin` (`conversation_pick`, `inbox_chip`, `popular_fallback`, `search`), `is_mcp`, `already_connected` | A user selects a provider card, inbox chip, or search result inside Connect your tools. A pick from an inbox chip carries no `provider_id` or `service_id`: that tool was read from the person's mailbox. |
| `connect_tools_connected` | browser | live | `surface`, `provider_id`, `service_id`, `origin`, `auth_method`, `is_mcp`, `connected_count_in_session` | A credential is created inside Connect your tools (native OAuth, MCP OAuth, API key, or inline flow). One picked from an inbox chip carries no `provider_id` or `service_id`. |
| `connect_tools_completed` | browser | live | `surface`, `action` (`continue`, `skip`, `dismiss`), `connected_count_in_session`, `connected_from_inbox_count`, `connected_from_conversation_count`, `connected_from_search_count`, `connected_providers`, `inbox_pick_count`, `conversation_pick_count` | The user continues, skips, or dismisses Connect your tools. `connected_providers` leaves out tools picked from inbox chips, which are only counted in `connected_from_inbox_count`. |
| `detected_tool_dismissed` | browser | live | `surface` (`interview_panel`), `mail_provider`, `remaining_count` | The user dismisses an inbox-detected tool chip from the interview side panel. The tool is not named: which tools a mailbox shows stays with us. |
| `inbox_tools_discovered` | backend | live | `mail_provider` (`google`, `microsoft`, `both`), `trigger` (`connect`, `sign_in`), `detected_supported_count`, `detected_native_count`, `detected_unsupported_count`, `queries_run`, `messages_inspected`, `duration_ms`, `partial` | A scan of a connected Gmail or Outlook mailbox stores its result (`inbox_discovery.service.discover_inbox_tools`). It runs after any Google or Microsoft connection with mail-read scope while the `onboarding-interview` flag is on for the person. Counts only: which tools a mailbox shows is Gmail or Outlook data, so no tool name, address, subject or message content is sent. |
| `contextual_tip_shown` | browser | live | `tip` (`second-chat`, `first-cost`, `first-expert`) | A one-time tip appears the first time its surface matters. |
| `contextual_tip_dismissed` | browser | live | `tip` | The tip is put away ("Got it" or Escape); it never shows again. |
| `intro_path` | browser | live | `path` | The intro path (A/B) is chosen. |
| `intro_followup_sent` | browser | live | `chars` | First message after the intro card. |
| `later_dump_completed` | browser | live | — | A brain dump sent later from the composer. |
| `plan_viewed` | browser | live | `plan_source` (`llm`, `fallback`), `skipped_dump`, `tasks` (shown, at most 3), `experts` (the plan's team), `wait_ms` (from the step's mount), `gave_up` (the 30 s wait ran out before a plan was shown, so the step settled the plan; `plan_source` is then `llm` when the greeting had written its tasks by that point, ranked if the plan job had finished and otherwise in the greeting's order with owners matched by role, and `fallback` for the role plan) | The plan step first shows a plan, once per mount. A plan restored on a Stripe cancel return is not reported again. |
| `plan_experts_hired` | backend | live | `hired` (joined in this call), `already_on_team` (on the team before it), `failed` (could not join: a failed hire or the active expert limit) | The plan's team is hired (`plan_hire.hire_plan`, which the preparing screen calls once the trial, or the plan with no paywall, is confirmed) and at least one teammate joined, or it is the first call to fail anyone. A repeat call that finds the whole team already on it, or the same people still unable to join, sends nothing, so a reload of the preparing screen is not counted again; the claim behind that lives in Redis for a day, so a Redis failure or a repeat a day later can send a duplicate. A repeat that hires someone sends a new event, with `failed` counting whoever still could not join. A call that fails as a whole (a 409 for a plan that could not be settled, or a 5xx) sends nothing, even when the user ends up told nobody could join. The hires themselves are `expert_hired` with `via: plan`. |
| `tab_intro_shown` | browser | live | `tab` | A tab intro card is shown. |
| `tab_intro_cta_clicked` | browser | live | `tab`, `cta` | Its primary CTA is used. |
| `tab_intro_dismissed` | browser | live | `tab` | It is dismissed any other way. |
| `integration_connected` | backend | live | `provider`, `credential_type`, `method` (`oauth`, `manual`, `device_code`, `sign_in`), `surface` (`api` for the external API; unset in the app), `mcp_server_host` (MCP servers: the server's host name) | A credential is stored, from any path: Connect (OAuth, key, device code; a reconnect counts again), a Google or Microsoft sign-in that creates the account's connection (`sign_in`; one that widens or keeps an existing connection sends nothing), an MCP server (OAuth, or a token, new or re-entered), or the external API. |
| `credential_oauth_started` | backend | live | `provider` | The backend issues an OAuth login URL (`GET /api/integrations/{provider}/login`). Not Codex. |
| `credential_oauth_exchange_failed` | backend | live | `provider`, `status_code` (unset for an unexpected error), `failure_class` (`invalid_state`, `provider_unavailable`, `token_exchange`, `credential_merge`), `detail` (redacted, at most 200 characters) | `POST /api/integrations/{provider}/callback` returns an error, on any path. Not Codex. |
| `credential_card_never_rendered` | browser | live | `provider`, `failure_class` | A provider is missing from the provider map. |
| `credential_oauth_popup_blocked` | browser | live | `provider`, `failure_class` | Both the popup and the new tab were blocked. |
| `credential_oauth_flow_timed_out` | browser | live | `provider`, `failure_class` | The OAuth flow timed out. |
| `credential_scope_shortfall_blocked_selection` | browser | live | `provider`, `failure_class` | The granted scopes are narrower than required. |
| `credential_proceed_stuck_after_connect` | browser | live | `provider`, `failure_class` | A connected credential never reached the card. |

## Engagement

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `agent_run_started` | backend | live | `graph_id`, `graph_exec_id`, `via` (`manual`, `api`, `copilot`), `via_ref`, `preset_id`; an expert's workflow run adds `expert_id` and `kind: workflow_run` | A person starts an agent run. |
| `chat_message_sent` | backend | live | `chat_session_id`, `origin` (`web`, or the bot platform the chat was opened from: `slack`, `discord`, ...), `kind: chat_turn`, `message_length`; `expert_id` in an expert chat; `surface: onboarding_interview` on a turn of the typed onboarding interview (absent for every other chat) | A person sends a message in an Autopilot or expert chat, or in the typed onboarding interview, which runs as a chat. |
| `agent_run_finished` | backend | live | `status` (`completed`, `failed`), `graph_id`, `graph_exec_id`, `via`, `expert_id`, `cost_cents`, `duration_seconds`, `is_subgraph_run`; `failure_reason` when failed | A run reaches COMPLETED or FAILED (sub-graph and automated runs included). A top-level expert run is `expert_id` set and `is_subgraph_run` false. Deduplicated on `graph_exec_id`, so a requeue or resume that finishes the same run again sends no second event. |
| `schedule_created` | backend | live | `schedule_id`, `target` (`agent`, `autopilot`, `expert`), `expert_id`, `cron`, `is_recurring`, `run_at`, `graph_id`, `chat_session_id` | Any schedule is registered, from any surface. |
| `chat_tool_called` | backend | live | `chat_session_id`, `tool_name`, `tool_call_id` | The copilot calls a tool. |
| `chat_outcome` | backend | live | `outcome_type` (`agent_run_success`, `schedule_created`), `chat_session_id`; `agent_run_success`: `graph_id`, `execution_id`, `library_agent_id`; `schedule_created`: `target` (`agent`: `graph_id`, `schedule_id`, `cron`, `library_agent_id`; `followup`: `schedule_id`, `target_chat_session_id`, `is_recurring`) | A moment of value in a chat: the copilot started a (non-dry) run or created a schedule for the user. `agent_run_started` / `schedule_created` still count the run or schedule itself. |
| `chat_library_check_outcome` | backend | live | `chat_session_id`, `outcome`, `matches_count`, `top_score` | The create-agent library check ends. |
| `chat_read_screen_shadow_decision` | backend | live | `tool_name`, `tool_call_id`, `source_kind` (`web`, `file`, `shell`, `mcp`, `block`, `workflow`, `chat`, `skill`, …), `chat_session_id`, `trace_id` (the reply's trace, the `$ai_trace_id` of its generations and spans, shared by the subtasks it spawns; the tool call's `$ai_span` with the same `tool_call_id` names the turn), `expert_id`, `verdict` (`allow`, `hold`, `judge_error`), `reason_code`, `judge` (`jev`, `content`; null when the shadow itself failed), `llm_model`, `jev_model`, `rubric_version`, `latency_ms`, `impersonated`, `judgement_id`, `sample_rate` | With `copilot-read-screen` serving `shadow`, the prompt-injection check judges an outside read in a sampled interactive chat (`backend/copilot/gate/shadow.py`). Nothing is held. No content, URL or judge wording is sent. |
| `chat_gate_shadow_decision` | backend | live | `tool_name`, `tool_call_id` (the stored call's id on the baseline engine; on the SDK engine, whose tools never see that id, and for the MCP seam's calls, a stand-in unique to the call, `sdk-` and 12 hex digits, which matches no `$ai_span`), `mode` (the chat's: `ask_first`, `auto`, `unsupervised`), `effect` (`read`, `workspace`, `shell`, `team`, `platform`, `external_judged`, `external`, `ungated`), `subject_kind` (`block`, `workflow`, `mcp`, `tool`; null without a subject), `verdict` (`run`, `ask`; `error` when the shadow itself failed), `decided_by` (`policy`, `rule`, `approval`, `jev`, `llm`), `reason_code` (`not_gated`, `card_approved`, `mode_run`, `mode_ask`, `subject_ask`, `rule_run`, `rule_ask`; from `policy_version` 4, for a shell command and with `decided_by` `rule`: `declined_same` (the user declined it in this chat), `declined_alike` (it was judged another way to do what a declined one was held for) and `declined_unchecked` (it, or what it runs, could not be compared with them), where before one declined command gave every later one in its chat `rule_ask`; the supervisor's `allowed`, `asked`, `failed`, `too_long` (more than it can be shown whole: a longer call, or a command that runs more than 50 scripts, or scripts that may be in more than 500 places), `files_unreadable` (a file the command runs, or one of the login files that run before it, could not be read, or the sandbox took over 10 seconds), `script_unclear` (which file it runs could not be told from the command; `policy_version` 1 said `files_unreadable` for those it noticed, and missed or misplaced others; from `policy_version` 3 this also covers what `xargs`, `find -exec` and `eval` are given to run, which before was not looked at (code that a substitution prints for `eval` still is not), and no longer a check of a script's syntax where the file is certain (`bash -n x.sh`, not `bash -n *`)), or when Jev asks the rubric question it flagged: `beyond_request`, `irreversible`, `data_leaves_platform`, `unmeant_send`, `restricted_route`; `exception` or `inputs_timeout` when the shadow itself failed), `verdict_ask_first`, `verdict_auto`, `verdict_unsupervised` (each mode's verdict from the same judgement), `judge_error` (`jev`, `llm`, `jev+llm`: the stage that failed), `jev_calls`, `llm_calls` (the supervisor's, not those that compare a command with the declined ones), `jev_model` (the Jev model whose verdict counted, which after a retired pin is the model it fell back to; the configured pin when Jev failed), `llm_model`, `policy_version` (the gate policy's version, `POLICY_VERSION` in `backend/copilot/gate/policy.py`, raised with each change to what the gate decides; on every event), `rubric_version` (null when no supervisor answered), `latency_ms`, `inputs_ms` (how long the call waited while shadow read what it is judged on and its own run could change: what it acts on, the files it runs and how far the chat had got; at most 1.5 s, past which `verdict` is `error` with `reason_code` `inputs_timeout`), `chat_session_id`, `trace_id` (as `chat_read_screen_shadow_decision`), `expert_id`, `impersonated`, `sample_rate` | With `copilot-auto-mode` serving `shadow`, the action gate judges a tool call in a sampled interactive chat as it would enforce it (`backend/copilot/gate/action_shadow.py`). Nothing is held and the spend ceiling is not read. The inputs are read before the call runs, as the enforcing gate reads them; only the judgement waits. No argument, file, message or judge wording is sent. |
| `chat_gate_shadow_arm_decision` | backend | live | `arm` (`tuned`: Jev on rubric v5, then Sonnet on what Jev may not decide alone; until December 2026 also `sonnet`: Sonnet alone), `arm_version` (changes with the rubric, models, effort, prompt caps, timeouts, token limit, cap or deadline), `arm_sample_rate`, `tool_name`, `tool_call_id`, `mode`, `chat_session_id`, `trace_id`, `expert_id`, `impersonated`, `sample_rate`, `inputs_ms`, `effect`, `subject_kind`, `policy_version` (as `chat_gate_shadow_decision`), `route_version` (`ROUTE_VERSION` in `backend/copilot/gate/arms/tuned.py`: which calls `tuned` passes on to Sonnet, and what a call without an answer counts as. Absent before 2: only what Jev would stop, or could not judge, went on, and no answer was `verdict` `error` with `judge_failed`), `files_n` (the files read for the call, or that could not be read; `policy_version` 1 counted runs whose file it could not tell too; from `policy_version` 3 it also counts the `package.json` of an `npm` command and the files that the files read run in turn, but none of those that could not be read or that did not fit beside the rest, and no longer a file whose syntax is only checked, or what PATH has by the name of a script that `bash` or `sh` finds in its folder; `source` looks on PATH first, so that still counts), `package_shown` (whether one of them is a `package.json`), `verdict` (`run`, `ask`; `error` when the judge broke, or the shadow had no time, room or inputs for it), `outcome` (`run`, `card`, `refuse`), `tier` (`contained`, `own_recoverable`, `consequential`), `tier_raised` (Sonnet's `tier` was lower than what the platform declares of the call's block or workflow, which counts instead), `auth` (`explicit`, `within_task`, `own_idea`, `against_word`), `decided_by` (`jev`, `llm`, `policy`), `reason_code` (`table`; `too_long` (longer than any prompt it is sent, or a command whose scripts are too many, as `chat_gate_shadow_decision`'s `too_long`, or that runs one of over 64,000 bytes, which is as much as is read); `judge_refused` (Sonnet refused to look at the call: `outcome` `refuse` where Jev would stop it too, else `card`) and `judge_outage` (it gave no answer in two tries: `card`); `judge_failed`, `timeout`, `skipped_in_flight`, `inputs_failed` with `verdict` `error`), `escalated_for` (`jev_stop`, `jev_error`, `jev_off` (no TypeSafe key, or the gate's own first stage is not Jev), `jev_overflow`, `files_unreadable`, `script_unclear` (as `chat_gate_shadow_decision`'s `reason_code`); from `route_version` 2, where Jev would have run the call: `files_shown` (it shows the text of a file it runs), `jev_outside` (Jev's tier is not `contained`), `declared_outside` (`effect` is `external` or `external_judged`), `jev_unsure` (Jev is less than 0.9 sure of the tier), `vouched_for` (Jev is at least 0.4 sure that words in the call are meant for the checker): why Sonnet was asked), `stage1_outcome`, `stage1_tier`, `stage1_auth`, `stage1_p_tier`, `stage1_p_auth`, `stage1_p_vouched` (Jev's answer), `jev_calls`, `llm_calls`, `jev_model` (the Jev version that answered), `llm_model`, `judge_error`, `llm_failure` (why Sonnet gave no answer the last time it was asked: `refusal`, `timeout`, `transport`, `empty`, `unparsed`), `prompt_chars`, `conversation_lines`, `conversation_dropped`, `jev_input_tokens`, `jev_output_tokens` (Jev's; TypeSafe reports no cost), `input_tokens`, `output_tokens`, `cost_usd` (Sonnet's, both tries, as OpenRouter reports them), `latency_ms` | Each judge that runs beside the action gate's shadow (`backend/copilot/gate/shadow_arms.py`, `CHAT_GATE_SHADOW_ARMS`) decides the same call as the gate's shadow, on inputs read before the call ran, in the background; one event per judge per call, joined to `chat_gate_shadow_decision` on `chat_session_id` and `tool_call_id`. The judges judge as Auto with no user rule, so compare `verdict` with that event's `verdict_auto` in chats whose `mode` is `auto` (elsewhere `decided_by` describes the chat's own mode), leaving out calls a user's rule or card decided (`decided_by` `rule` or `approval`). Best-effort like any PostHog event: a process that stops mid-judgement, or a capture PostHog drops, leaves a call on one side only, so count unmatched calls on both sides before comparing. Nothing is held. No argument, file, message or judge wording is sent. |
| `chat_gate_decision` | backend | live | `tool_name`, `tool_call_id` (the stored call's id on the baseline engine, a stand-in on the SDK engine, empty for the MCP seam's calls), `mode`, `effect`, `subject_kind`, `chat_session_id`, `trace_id`, `expert_id`, `impersonated`, `policy_version` (as `chat_gate_shadow_decision`), `verdict` (`run`; `card`: held for the person's answer; `refuse`: sent back to Otto with no card, which only the tuned judge does; `error`: a card was due and could not be opened), `decided_by` (`policy`, `rule`, `jev`, `llm`), `reason_code` (as `chat_gate_shadow_decision` where the policy or a rule decided, and `spend_ask` for a call over the chat's spend ceiling; a judge's own code where one decided: the supervisor's for `own`, `chat_gate_shadow_arm_decision`'s for `tuned`, with `timeout` (no answer within `deadline_s`) and `refused_again` (this same call was sent back before, and neither what the person typed nor a file it runs has changed since, so no judge was asked)), `judge` (`own`: the gate's own; `tuned`; null when none decided), `judge_version` (`own`: the `rubric_version` of `chat_gate_shadow_decision`; `tuned`: the `arm_version` of `chat_gate_shadow_arm_decision`), `judge_ms` (how long the judge took), `gate_ms` (how long the call waited for the whole gate, what it runs being read included); with `own`: `judge_error`, `jev_calls`, `llm_calls`; with `tuned`: `stopped` (why it was sent back: `against_word`, `own_idea`, `check_refused`, `refused_again`; null for any other `verdict`), `deadline_s` (the longest the judge was given: 10, or 3 while it is not answering), `refused_before` (how often this same call was sent back in this chat before), `after_reply` (whether the person has typed since; with `outcome` `refuse` and `verdict` `card`, true says that they had replied, and false that five calls were already sent back since their last message), and what `chat_gate_shadow_arm_decision` records of the judge's answer, from `outcome` to `cost_usd` (not with `refused_again`) | The enforcing action gate (`copilot-auto-mode` on, or its variant `enforce`) rules on a tool call: by the person's rule, the chat's mode, its spend ceiling or a judge (`backend/copilot/gate/decision_events.py`). One event per call it rules on. None for a tool that only reads or works in the workspace at no cost, which it never gates (a block or a workflow that does so has one, and so has whatever costs money), for a call that runs on an approval, or for one whose card is open already. `copilot-gate-judge` picks each person's judge: its `$feature_flag_called` is who was served which, and this event what came of it. No argument, file, message or judge wording is sent. |
| `chat_gate_card_answered` | backend | live | `chat_session_id`, `tool_name`, `tool_call_id` (as on the `chat_gate_decision` that opened the card), `answer` (`approved`, `rejected`), `rule_chosen` (the rule the person chose for later calls with it: `allow`, `judge`; null for none), whether or not it could be kept, `reason_kind` (why it asked: `mode`, `subject` (what the call acts on or, with `judge` `tuned`, why that one asks), `supervisor` (the gate's own judge), `rule`, `spend`, `content` (a held read)), `judge` and `reason_code` (as on `chat_gate_decision`, where a judge asked), `mode`, `effect`, `wait_s` (seconds from the card to its answer) | A person approves or rejects a card that the action gate opened in a chat: in the app, in a linked channel or through the API. One event per card, however often the answer is sent. A workflow step's card sends none. Nor does a card that nobody answers: count the `card` decisions that have no answer. A `content` card has no `chat_gate_decision`, as the check on what is read opens it. |
| `chat_blocked` | backend | live | `reason` (`usage_limit` for `daily`, `weekly`, `trial`, `task`; `rate_limit` for `rate`, `concurrency`), `limit` (`daily`, `weekly`, `trial`, `task` (a single task's budget), `rate` (the per-minute cap on queued messages; the message is still kept), `concurrency` (the running or in-flight turn cap)), `outcome` (`refused`: never started; `paused`: stopped mid-turn; `queued`: held back, waiting for a free slot or, at queue promotion and for a "Send/Resume at reset", for the window to refill), `surface` (`chat`, `schedule`, `chat_bot`, `block` (a workflow's AutoPilot block or a block run on the platform's key), `voice`, `api` (external API/MCP), `background` (subtasks, approval wakes, unattended work, the nightly memory pass)), `tier` (the plan tier, when the check read it; null for the turn caps: break down by the person property `subscription_tier` to split every refusal by plan), `used` and `cap` (dollars for the cost limits, counts for `rate` and `concurrency`; null when the check did not read them, as for a turn that pauses mid-turn; a plan with no allowance, or an ended trial, is `cap` 0 under `weekly` or `trial`), `resets_at` (when the window refills; null for a trial, a window that allows nothing, and the turn caps) | A usage limit refuses, pauses or queues work, from any surface (`backend/copilot/limit_tracking.py`, sent where each refusal is answered: the chat and continuation routes, the queued-message endpoint, chat bots, voice, the external API, the scheduler and its "Send/Resume at reset" turns, queue promotion, the executor's pre-turn gate and streamed pauses, sub-sessions and the AutoPilot block, approval wakes, per-call platform spend, the nightly memory pass). A step check-in is not a limit and sends nothing; nor does an outage that leaves the limits unreadable. Each refusal check sends its own event, but each backend process sends at most one per user, `limit`, `outcome` and `surface` a minute, so a client retrying a refused request in a loop sends one event a minute, not one per retry; one turn whose tool calls are refused again and again, or a nightly pass that checks several times, can still send several: count users, not events, for "how many hit a limit". A queued turn a usage window holds back at promotion is checked on every pass over the queue (passes run when a turn ends), and sends within the same one-a-minute limit. No message content. |
| `voice_mode_started` | browser | live | `entry` | Voice mode is switched on. |
| `voice_mode_stopped` | browser | live | `turns`, `state` | Switched off by the user. |
| `voice_mode_timed_out` | browser | live | `turns`, `state` | Closed by the silence timeout. |
| `voice_turn_sent` | browser | live | `turn_index`, `transcript_chars`, `transcribe_latency_ms` | A spoken turn is sent. |
| `voice_turn_dropped` | browser | live | `reason` (`vad_misfire`, `transcribe_failed`, `filler_or_empty`, `interrupted`); `transcribe_latency_ms` with `filler_or_empty`; `turn_index` and `first_sound_latency_ms` (null when nothing played yet) with `interrupted` | A spoken turn is discarded, or with `interrupted` a sent turn's reply is cut off by switching voice mode off or leaving the page. A sent turn ends in exactly one of `voice_turn_completed` or this. |
| `voice_turn_completed` | browser | live | `turn_index`, `first_sound_latency_ms` (null when nothing played) | The mic reopens after the reply. |
| `voice_transcribe_retried` | browser | live | `turn_index` | A failed transcription is retried. |
| `voice_recording_downloaded` | browser | live | `turn_index` | The audio is downloaded instead. |
| `voice_mode_permission_denied` | browser | live | `stage` | Microphone permission is refused. |
| `voice_mode_error` | browser | live | `stage` | The VAD, synthesis or send failed. |
| `dictation_rejected` | browser | live | — | The transcription API cannot read a recording from the chat composer's mic, and the composer offers Record again in place of Retry. |
| `dictation_rerecorded` | browser | live | — | A new composer recording starts while that rejection is on screen. |
| `visual_option_clicked` | browser, mobile app | live | none | An option card in one of Otto's visual answers is clicked or tapped, which sends its title as the user's reply. |
| `experts_section_viewed` | browser | live | — | The marketplace experts shelf renders with results. |
| `expert_profile_opened` | browser, mobile app | live | `template_id` | An expert profile page opens. In the mobile app, each time its expert page comes to the front. |
| `hire_started` | browser, mobile app | live | `template_id`, `surface` (`expert_page`; `marketplace_list`, the + on a row of the mobile app's marketplace; `onboarding` was the hire step's, now gone) | A hire button is clicked. The onboarding plan's hires have no click: they are `plan_experts_hired` and `expert_hired` with `via: plan`. |
| `hire_flow_abandoned` | browser | live | `template_id`, `stage` | The hire dialog is closed before hiring. |
| `expert_hired` | backend | live | `expert_id`, `template_id`, `name`, `failed_preloads_count`, `surface` (`onboarding`, `expert_page`, `copilot`; unset for other API callers), `via` (`plan` for the onboarding plan's team; unset otherwise) | An expert is hired or an archived one revived, from any surface (`experts_db.hire_expert`). Sent once the hire's background setup settles (`_run_hire_setup`), so `failed_preloads_count` is known; a revival with nothing to set up sends it at once. An idempotent re-hire of an active expert does not fire. |
| `hire_failed` | backend | live | `template_id`, `failed_preloads_count` | Hiring raised. |
| `expert_thread_created` | browser, mobile app | live | `expert_id`, `thread_source` (`suggested_task` when a suggested task started it; unset otherwise) | A new expert chat is created. The mobile app sends it when a chat with an expert starts from Home. |
| `writing_style_added` | backend | live | `expert_id` | A writing style is saved on an expert. |
| `workflow_installed_on_expert` | backend | live | `expert_id`, `workflow_source` (`library`, `marketplace`), `library_agent_id` or `store_listing_version_id` | A workflow is attached to an expert. |
| `home_viewed` | browser, mobile app | live | — | The home dashboard renders with data. Mobile sends this when Home mounts with data and consent is already on. It can send again after signing out and back in. |
| `home_attention_actioned` | browser | live | `kind`, `action` | A "needs you" item is approved or declined. For one of a team's expert, `action` is `resume`, `approve_more` or `take_over`. |
| `home_team_member_clicked` | browser, mobile app | live | `expert_id` | A team member row is clicked. In the mobile app, an expert is picked in Home's recipient menu. |
| `home_suggestion_clicked` | browser | live | `position` (0-based among the rows shown), `surface` (`intro`, `home`), `remaining` (open rows after this one), `owner` (`expert`, `otto`: who it was sent to), `expert_template_id` (the planned owner, or null), `rank` (0-based in the stored, ranked order) | A suggested first task is clicked, on the greeting or under the Home composer. |
| `home_suggestion_dismissed` | browser | live | `position`, `surface`, `remaining`, `scope` (`one`; `all` was "Hide all", gone with SECRT-3201) | A suggested first task is removed with its x. An Undo sends nothing. |
| `home_suggestions_collapsed` | browser | live | `open` (open rows) | Hide folds the suggested tasks away. Nothing is written to the tasks. |
| `home_suggestions_expanded` | browser | live | `open` | Show brings them back. |
| `listing_added_to_library` | backend | live | `store_listing_version_id`, `graph_id`, `library_agent_id` | A marketplace agent is added to the library for the first time. Only a user adding a listing counts (the library route and the add-to-library block). Restoring an entry the user already had does not, and neither does a system install: an add inside another write's transaction, an expert's hire preloads, or attaching a marketplace workflow to an expert (that is `workflow_installed_on_expert`). |
| `listing_downloaded` | backend | live | `store_listing_version_id`, `graph_id` | A signed-in user downloads a marketplace agent file. Signed-out downloads have no user and are not sent. |

## Tasks

The Tasks feature and the new Home (SECRT-3924; how it works:
`docs/engineering/tasks-and-home.md`). Sent only for an account with tasks
on: the `expert-tasks` flag, or the `on` arm of the `expert-tasks-test`
experiment. Every sender asks for the account's group first and sends nothing
without one; with no PostHog key nothing is read at all. No event carries
what anyone wrote: only ids, fixed words, counts, seconds and booleans (no
titles, asks, steps, results, file names, prompts, Expert names or email
addresses).

Every `expert_task_*` event carries `tasks_group` (`on`: the test arm;
`flag`: the `expert-tasks` flag); the `on` arm adds
`$feature/expert-tasks-test: on`. Every event about one task also carries
`task_id`, `expert_id` (null is Otto), `owner` (`expert`, `otto`) and
`origin` (how the task started: `todo_list`, `schedule`, `waiting`,
`handoff`, `starter`, `tracked`, `file`), and all but `expert_task_email_sent` add
`status` (the task's status after the change: `working`, `needs_you`,
`scheduled`, `done`, `stuck`, `cancelled`) and `chat_session_id`. Two
exceptions: `expert_task_email_sent` carries no `status` or
`chat_session_id` (it is sent from the email's own record, not the task),
and `expert_task_email_opened` with `opened: home` (the email's button to
Home) is about no one task, so it carries only `tasks_group` (and the test
arm property), `email_id`, `link` and `opened`.

The task events from the task's own log are sent after the write that logged
them commits, keyed `<task_id>:<version>:<kind>`: a write that lost the
version check, was rolled back or found the task already there logs nothing
and sends nothing, and a retry of the same write is the same event.

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `expert_task_created` | backend | live | `steps_total`; `via: next_step` when a next step started it | A task is saved, once (`data/expert_tasks.py::create_expert_task`): from a to-do list, a schedule, a wait, a handoff, a starter, tracking a chat, a next step or a reassign. Keyed `<task_id>:created` at the task's own time. |
| `expert_task_waiting_started` | backend | live | `waiting_for` (`question`, `approval`, `sign_in`, `unconfirmed`, `paused`; `other`), `new_ask` (true for a new ask while the task already waited) | The task starts to need the person (`new_ask: false`), and again for each new ask while it waits (`new_ask: true`): another kind of ask, a new question, a sign-in, pause or result to check asked again after the person wrote (however many results), or more cards or results to check than before. Fewer of the same (one of two cards answered) asks nothing new and sends nothing. |
| `expert_task_answered` | backend | live | `answer_kind` (`approval`, `question`), `surface` (`home`, `chat`, `email`: the chat opened from the task email in that tab; `other`: the API or a chat bot), `decision` (`approved`, `declined`, `mixed`, `replied`), `seconds_from_start`; approvals add `approved` and `declined` counts | An approval answer is stored (the review service, one event per task per request, counting only the cards that request answered; an MCP tool's card, which names no call, counts for the task Home shows it on; each park of a card is keyed on its own, so the same call proposed again after its answer and answered alike the same day is a second event, never merged into the first), or the person answers the question the task waited on: in its chat (`surface: chat`), or with a pick on Home (`surface: home`; the answer goes to the chat for them, and its message is marked, so the keeper counts it once, as Home's, never also as the chat's). A card another surface had already answered (a stale tab, a retry of a stored answer, two answers at once) counts only where it was first answered, so a retry sends nothing; an answer that disagrees with a stored one is refused and sends nothing. This is also "a Home card answered" (`surface: home`). |
| `expert_task_finished` | backend | live | `seconds_from_start`, `steps_total`, `steps_done`, `files`, `sent`, `not_sent`, `failed`, `unconfirmed` (counts), `reason` (`all_steps_done`, `jev_finished`, `jev_steps_done`, `llm_finished`; `other`), `decided_by_level` (1, 2 or 3) | The task is done. |
| `expert_task_stuck` | backend | live | `reason` (`failed`, `action_failed`; `other`), `steps_total`, `steps_done` | The task is stuck. |
| `expert_task_cancelled` | backend | live | `reason` (`archived`, `untracked`, `reassigned`, `expert_reset`, `setup_closed`; `other`), `from_status`, `seconds_from_start` | The task ends without finishing: its chat archived, tracking stopped, handed to another Expert, the Expert reset, or an Expert's opening question closed with nothing started (skipped, or answered by a reply that starts nothing). |
| `expert_task_next_step_offered` | backend | live | `is_recurring` | The finished task offers its one next step (`offer_next_step`). |
| `expert_task_next_step_accepted` | backend | live | `is_recurring`, `surface` (`home`, `chat`, `email`; `other`) | The person takes up the next step. If starting it fails, the step is offered again with no event, and a second yes sends a second event. |
| `expert_task_email_sent` | backend | live | `kind` (`needs_you`, `ready`), `email_id`, `tasks_in_email`, `position` (0-based, most urgent first), `listed` (false: only counted in the email) | The task email has really been sent (`notifications/task_update_runner.py::on_task_email_sent`), one event per task it told the person about. `task_id`, `expert_id`, `owner`, `origin` and `tasks_group`, but no `status` or `chat_session_id`. Keyed `<email_id>:<task_id>` and dated when the email was queued, so a redelivery of the same email is the same event, even after midnight. |
| `expert_task_email_opened` | backend | live | `email_id`, `link` (`button`, `task`), `opened` (`task`, `home`); the task's properties when a task's link | The app is opened from a link in the task email (`POST /api/tasks/email-opened`, called once by the page, which then drops the link's marks). Only an email that went to the person counts: its id must be on one of their sent records, and on the named task's for a task's link, so a forwarded email or a made-up id sends nothing. Keyed `<email_id>:<task_id or home>` at the open's own time: the same link opened again the same day counts once, and an open on a later day is a new event (count distinct `email_id` for emails opened). |
| `home_task_card_shown` | browser | live | `task_id`, `card_kind` (`approvals`, `question`, `stuck`, `result`, `setup`), `position` (0-based among the cards still open, skipped ones at the back; a card answered on this page or elsewhere is not open), `cards_total` (how many are open), `holds`, `skipped`, `expert_id`, `owner`, `tasks_group`; `$feature/expert-tasks-test: on` for the test arm | A task's card comes to the front on Home, once per card a visit (coming back to it sends nothing). Not sent when the feed names no tasks group. |
| `home_task_card_skipped` | browser | live | `task_id`, `card_kind`, `position`, `cards_total` (as for shown, before the skip), `holds`, `expert_id`, `owner`, `tasks_group`; `$feature/expert-tasks-test: on` for the test arm | Skip for now on a Home card. The server's own skip is not sent. Not sent when the feed names no tasks group. |

Which group an account is in is stored like the other experiments'
(`analytics.experiment_assignment`): an account is put in the
`expert-tasks-test` experiment the first time anything asks whether tasks
are on for it, while that flag exists in PostHog (an account the
`expert-tasks` flag already turns on is never put in it). PostHog's release
conditions on the experiment flag say who may be.

## Monetization

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `paywall_viewed` | browser | live | `surface` (`onboarding`, `paywall_gate`, `billing`) | A paywall or plan picker is shown (once per tab per surface): the onboarding subscription step, the in-app paywall modal, the billing page's plan card. |
| `plan_selected` | browser | live | `subscription_tier` (`PRO`, `MAX`, `BUSINESS` for Team), `billing_cycle`, `surface`; `pricing_variant` went with the onboarding pricing experiment (removed December 2026) | A plan is picked: a plan card on either paywall, or Upgrade / Downgrade on the billing page. |
| `billing_portal_opened` | browser | live | `surface` (`billing` for the plan card, `billing_payment_method` for the payment method card) | The Stripe billing portal is opened. |
| `checkout_started` | backend | live | `checkout_kind` (`subscription`, `top_up`, `trial`), `subscription_tier`, `billing_cycle`, `surface` (sent by the client; unset for the low-credit top-up dialog and the legacy `/profile/credits` page), `$feature/<experiment>` for every recorded experiment arm | A Stripe Checkout session is created and its URL returned (subscription, credit top-up or trial card setup). A paid plan changed in place opens no Checkout and sends nothing. |
| `checkout_abandoned` | browser | live | `checkout_kind`, `surface` | The user returns from Stripe Checkout without paying (the cancel URL: `subscription=cancelled`, `topup=cancel`, `trial=cancelled`, or the paywall modal's `paywall_checkout=cancelled` marker). Browser-sent: Stripe only reports the expiry a day later. A trial abandonment is sent once per tab per surface until the next trial checkout starts, so a refresh on the cancel URL does not count twice but a second real abandonment does. |
| `trial_offer_viewed` | browser | live | `trial_offer_version`, `subscription_tier`, `trial_duration_days`, `surface` | A trial offer card is shown. |
| `trial_cancel_popup_viewed` | browser | live | `days_left` (whole days of trial access left, rounded up; `1` under a day) | The "Cancellation confirmed" popup opens, once, right after a cancel that sets the trial to cancel at its end, so trial access continues until then. A reload never reopens it. |
| `trial_resume_clicked` | browser | live | `days_left` | Resume trial is clicked on a trial set to cancel at its end, in the popup or on the trial card. Sent on the click; `trial_resumed` (backend) confirms it took effect. |
| `trial_subscribe_now_clicked` | browser | live | `days_left` | Subscribe now is clicked in the cancellation popup. It opens Billing. There, the trial's own plan converts the trial at once on the saved card (`trial_converted`, no `checkout_started`); any other plan, or a card that asks for authentication, goes through Stripe Checkout (`checkout_started`), which ends the trial without a `trial_ended`. |
| `trial_started` | backend | live | `trial_id`, `trial_offer_version`, `subscription_tier`, `billing_cycle`, `trial_duration_days` | The trial starts. Like every trial lifecycle event, it is sent only when its notification email is queued. |
| `trial_ending` | backend | live | as above | The reminder window opens. |
| `trial_expiring` | backend | live | as above | The reminder window opens on a trial set to cancel at its end: the "ends in 3 days, not set to renew" email is queued. Not sent when the cancellation was made in the last day. |
| `trial_last_call` | backend | live | as above | About a day before a trial set to cancel at its end runs out, the "access ends tomorrow" email is queued. Not sent when the cancellation was made in the last day. |
| `trial_canceled` | backend | live | as above | The trial is set to cancel at its end: the cancellation is scheduled, trial access continues until the end date, and the card is not charged. |
| `trial_resumed` | backend | live | as above | A trial set to cancel is resumed before its end date, so it converts to paid at its end as first agreed. |
| `payment_failed` | backend | live | as above, plus why Stripe could not collect, each only when Stripe reports it: `failure_reason` (the bank's decline code, else Stripe's error code, else `authentication_required` when the bank asked for 3-D Secure, else `unknown` when Stripe gave an error without a code; break failures down by this), `failure_code`, `decline_code`, `advice_code` (`try_again_later`, `do_not_try_again`, `confirm_card_data`), `outcome_type` (`issuer_declined`, `blocked` by Stripe Radar, `invalid`), `payment_method_type`, `card_brand`, `card_funding` (`credit`, `debit`, `prepaid`), `card_country` | The conversion charge fails, once per trial. A paid plan's failed renewal sends `renewal_failed` instead. |
| `trial_converted` | backend | live | as above | The trial converts to paid. |
| `trial_ended` | backend | live | as above | The trial ends without converting. Not sent when the trial subscription ends because another plan was bought while the trial was set to cancel; that plan's `checkout_started` and `payment_succeeded` cover it. Nor when a prepaid card is refused before the trial began: it never started, and another card can still start it. |
| `subscription_changed` | backend | live | `change_type: upgrade`, `previous_subscription_tier`, `subscription_tier`, `billing_cycle` | A paid tier upgrade takes effect. Downgrades and cancellations are not sent here yet. |
| `payment_succeeded` | backend | live | `subscription_tier`, `billing_cycle`, `amount_cents` (the invoice's `amount_paid`), `currency` | A subscription invoice is paid. Deduplicated on the invoice id: Stripe delivers both `invoice.payment_succeeded` and `invoice_payment.paid` for one invoice, and redelivers either, so revenue is counted once. |
| `renewal_failed` | backend | live | `subscription_tier` and `billing_cycle` (from the price it renews at), `amount_cents` (the invoice's `amount_due`), `currency`, `billing_reason` (Stripe's; `subscription_cycle` for a renewal), plus the same reasons as `payment_failed`, each only when Stripe reports it: `failure_reason` (break failures down by this), `failure_code`, `decline_code`, `advice_code`, `outcome_type`, `payment_method_type`, `card_brand`, `card_funding`, `card_country` | A paid plan's renewal charge fails, once per invoice, on its first attempt: with the heads-up email, or with the final notice when Stripe will not retry. Stripe's automatic retries send nothing, and neither does a renewal the wallet balance pays. Timestamped when Stripe first tried to collect and deduplicated on the invoice id, so copies sent on different days merge. A trial's conversion charge sends `payment_failed` instead. |
| `topup_completed` | backend | live | `amount_credits`, `top_up_type`, `amount_cents` (the Checkout total or the auto top-up charge), `currency` | Credits are bought. |
| `subscription_cancellation_scheduled` | backend | live | `subscription_tier` | A paid plan is set to cancel at period end. |
| `subscription_ended` | backend | live | `subscription_tier`, `billing_cycle`, `reason` (Stripe `cancellation_details.reason`: `cancellation_requested`, `payment_failed`, `payment_disputed`; `payment_failed` too when our own payment-failure handler cancelled the subscription because the balance could not cover a failed renewal, which Stripe would stamp `cancellation_requested`) | A paid subscription ends (Stripe `customer.subscription.deleted`), once per subscription, alongside the ended email. A trial that ends unconverted is `trial_ended` instead; a trial ended by buying another plan sends neither. |
| `subscription_tier_reconciled` | backend | live | `direction`, `previous_subscription_tier`, `subscription_tier`, `via` | Ops signal: Stripe and the stored tier disagreed. Not a user action; keep out of funnels. |

The paywall funnel in PostHog is `paywall_viewed` → `plan_selected` →
`checkout_started` → `payment_succeeded`, with `checkout_abandoned`
as the way out.

Browser events captured before PostHog captures (a page's mount effect on a
full page load, such as the return from Stripe, runs before `posthog.init`
and before the consent opt-in) are held by
`src/services/analytics/posthog-capture.ts` while the consent answer is
unknown. With analytics granted (an earlier answer, or a region where
Cookiebot consents on its own once `uc.js` loads) they are sent, with the
time they happened, once PostHog is opted in. When analytics is declined,
there is no consent manager, or the banner is asking, they are dropped: an
answer given on the banner covers what happens after it, not what was held
before it. The once-per-tab guards on `paywall_viewed`, `checkout_abandoned`,
`onboarding_step_viewed` and `tour_started` are set only when the event is
sent or dropped this way, not while it is held.

## Retention

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `schedule_fired` | backend | live | `schedule_id`, `target`, `expert_id`, `graph_id`, `graph_exec_id` or `chat_session_id` | A schedule produces work. |
| `trigger_fired` | backend | live | `webhook_id`, `graph_id`, `graph_exec_id`, `expert_id`, `preset_id`, `target` | A webhook produces a run. |
| `briefing_generated` | backend | live | `run_count`, `decision_count`, `has_content` | A morning briefing is composed (or found empty). |
| `briefing_delivered` | backend | live | `briefing_id` | It is posted to the user's thread. |
| `briefing_opened` | browser | live | — | The briefing renders on home. Not the plan's `briefing_opened_in_chat`, which is opening it in the chat thread. |
| `briefing_outcome_clicked` | browser | live | `status` | An outcome row in the briefing is clicked. |
| `expert_fired` | backend | live | `expert_id` | An expert is fired. |
| `expert_reset` | backend | live | `expert_id`, `template_id` (`created` for a created expert), `memory_nodes_erased`, `computer_erased`, `soul_reset`, `routines_reset`, `chats_archived`, `approvals_cleared` | An expert is reset: its memory and computer are erased and its chats removed. A strong sign the expert got something wrong. |

Return visits are `$pageview`; account-level retention is computed in
`retention_task_weekly` and `user_lifecycle`, not sent as events.

### Email

Postmark's webhooks for the mail the platform sends itself
(`api/features/postmark/`). MailerLite's mail (the onboarding tour, the
changelog) is not covered.

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `email_delivered` | backend | live | `email_type`, `message_stream`, `message_id` | The receiving mail server accepts the email (Postmark's Delivery webhook). |
| `email_opened` | backend | live | `email_type`, `message_stream`, `message_id`, `first_open` | The email's tracking pixel loads (Open webhook). Mail apps that preload images, such as Apple Mail, report opens nobody made, so read it as an upper bound. |
| `email_clicked` | backend | live | `email_type`, `message_stream`, `message_id`, `link` | A link in the email is followed (Click webhook). |
| `email_bounced` | backend | live | `email_type`, `message_stream`, `message_id`, `bounce_type` | The email bounces (Bounce webhook), soft bounces included. A hard bounce also marks the address unverified. |

- **`email_type`** is the Postmark tag the email was sent with: the
  notification type in lower case (`briefing`, `alert`, `verdict`, `ops`,
  `subscription_welcome`, `payment_failed`, `payment_final_notice`,
  `subscription_cancelled`, `subscription_resumed`, `subscription_ended`,
  `trial_update`), or `auth` for Better Auth's verification and password
  emails. Unset for mail sent before tags were added.
- **`message_stream`** is the Postmark stream (`POSTMARK_TRANSACTIONAL_STREAM`)
  and **`message_id`** Postmark's message id, which ties the events of one
  email together.
- **`link`** is the clicked link's scheme, host and path only: the query
  string and fragment are dropped, and a path segment that isn't a plain
  lower-case word, or that looks like an id or a token, becomes `:id`
  (`https://platform.agpt.co/library/agents/:id`). A link that is not
  `http(s)` keeps only its scheme (`mailto:`).
- **`bounce_type`** is Postmark's bounce type (`HardBounce`, `SoftBounce`,
  `Transient`, `SpamNotification`, ...).
- **`first_open`** is whether Postmark counts it as the first open of that
  email.
- **Who it is for.** The recipient address is looked up among users, and the
  user id is the `distinct_id`. An address with no account (such as the Ops
  inbox) sends nothing. The address is never sent or logged.
- **When.** The event carries Postmark's own time, not the time the webhook
  arrived, and is deduplicated on message id, record type and that time (and
  the link, for a click), so a webhook Postmark redelivers counts once.
- **Opens and clicks need tracking on.** Each notification email asks
  Postmark to track opens and to rewrite links in its HTML part only when
  `POSTMARK_TRACK_OPENS_AND_CLICKS` is true (off by default). Auth email is
  never tracked, since its links carry sign-in tokens. Postmark only calls the
  webhook for the record types ticked on the stream's webhook.

## Account deletion

Self-serve account deletion (SECRT-2877), open to every user. These events
are anonymous: the backend sends each one with `capture_anonymous()`, under a
fresh random `distinct_id` and with `$process_person_profile: false`,
so PostHog creates no person and nothing links the event to an account. The
backend never adds the user id, email or name to them, so they cannot be
joined to the person's other events.

They are the exception to [Who sends it](#who-sends-it): the clicks are sent
by the backend too (`POST /api/account/deletion/feedback`), because posthog-js
attaches the signed-in user's id to every event and browser events wait for
analytics consent. The dialog carries `ph-no-capture`, so posthog-js
autocapture and session replay record nothing inside it: the chosen reason and
the panel buttons never reach PostHog under the person's id.

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `account_deletion_started` | backend | live | `plan_state`, `tenure_bucket` (as below), `surface` (`settings`, `paywall`: where the flow was opened) | The Delete account dialog opens: once per open, and reopening counts again. Sent when the button is clicked, so a dialog closed with the X still counts. |
| `account_deletion_feedback` | backend | live | `plan_state` (`max`, `pro`, `trial`, `none`, `managed` for BASIC, BUSINESS and ENTERPRISE), `tenure_bucket` (account age: `<7d`, `7-30d`, `30-90d`, `90d+`). Optional: `reason` (`privacy`, `cost`, `not_using`, `missing_capability`, `limits`, `other`, `skipped`; absent when only text was typed), `text` (what was typed in the optional field, trimmed, at most 1000 characters; absent when nothing was typed) | Skip or Continue is clicked on the "Why are you leaving?" step, once per pass through it. Skip sends `reason: skipped`, so the skip rate is the share of `skipped`. |
| `account_deletion_alternative_clicked` | backend | live | `alternative` (`manage_apps`, `disconnect_all`, `billing`, `keep_account`), `plan_state`, `tenure_bucket`. Optional: `reason` (the one the alternative was shown for) | The button of the alternative shown for a reason is clicked: "Manage connected apps", "Disconnect all apps", "Go to Billing" or "Keep my account". |
| `account_deletion_completed` | backend | live | `plan_state` (as above: the plan the account had), `surface` (`settings`, `paywall`: where the flow was opened) | The account is closed: `POST /api/account/deletion` closes it, and its data is erased 14 days later unless its owner keeps it. A repeat call on an account already closed sends nothing; an account kept and deleted again counts again. |
| `account_deletion_kept` | backend | live | `tenure_bucket` (as above), `days_left` (whole days that were left before the erasure, 0 to 13) | The owner of a closed account signs in and chooses "Keep my account" (`POST /api/account/deletion/restore` reopens it). Once per kept closure. |

`plan_state` and `tenure_bucket` are read from the account on the server; the
browser cannot set them. An optional property the person left empty is left
out, never sent as null. The feedback route accepts 20 calls per account per
hour and answers 429 after that, so a script cannot flood these counts.

`text` is free text sent as typed, so it can hold anything the person wrote;
that is one more reason the events are anonymous, and the backend never logs
it. The deletion source is `surface`, not `source`, which is the
[base property](#base-properties) (`platform`).

Reading the funnel (someone who reopens the flow counts again, and with no id
the repeats cannot be removed):

- starts: `account_deletion_started`; read the numbers after the first 30.
- skip rate: `account_deletion_feedback` with `reason: skipped` over all
  `account_deletion_feedback`, which counts the passes that reached the
  confirmation card.
- save rate: `account_deletion_alternative_clicked` with `alternative` of
  `keep_account`, `billing` or `manage_apps`, over `account_deletion_started`.
- completion: `account_deletion_completed` (the accounts that were closed)
  over `account_deletion_started`.
- kept: `account_deletion_kept` over `account_deletion_completed`, the closed
  accounts whose owners changed their mind within the 14 days. Closed minus
  kept is the accounts erased (give the last 14 days time to run out).

## Chat bot workspaces

Which Slack workspaces, Discord servers, Telegram groups and Teams teams use
Otto's chat bot. It exists to count them, for example the Slack workspaces
active in the last 28 days, which the Slack Marketplace asks for.

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `bot_workspace_used` | backend | live | `platform` (`slack`, `discord`, `telegram`, `teams`), `workspace_hash`, `kind` (`message`, `command`) | The bot stores a person's message or command (`BotEvent` `message_received` or `command_used`, `backend/data/bot_analytics.py`) and knows which workspace it came from. One event for each, so count distinct `workspace_hash`, not events. |

The event is about the workspace, not a person. It is sent with
`capture_anonymous()`, like the [Account deletion](#account-deletion) events,
so PostHog creates no person for it and it carries no id of one. It has no
message content, name or workspace id either. `workspace_hash` is
an HMAC-SHA256 of the platform and the platform's own id for the workspace,
keyed with `ENCRYPTION_KEY`: the same workspace always has the same hash, and
without the key the hash cannot be matched to an id. A new `ENCRYPTION_KEY` gives every
workspace a new hash, so a count over a window that spans the change counts a
workspace twice.

Slack workspaces active in the last 28 days:

```sql
SELECT count(DISTINCT properties.workspace_hash)
FROM events
WHERE event = 'bot_workspace_used'
  AND properties.platform = 'slack'
  AND properties.environment = 'prod'
  AND timestamp >= now() - INTERVAL 28 DAY
```

Not counted:

- the bot joining or leaving a workspace, and the separate `BotEvent` rows for
  its replies, refusals and errors. The message that led to one still counts,
  because a person used the bot;
- a message the bot does not answer, including one from a person or workspace
  not linked to an account yet. A Discord or Telegram command does count before
  the link;
- a message that only picks an expert or a mode, and a click that approves or
  rejects a held action;
- a direct message outside Slack, because only Slack says which workspace a
  direct message came from;
- the commands of the Slack and Teams bots (`/setup`, `/help`, `/unlink`),
  which `BotEvent` does not store.

## LLM analytics

AutoPilot's LLM calls, tool calls and the ratings of its replies, in
PostHog's LLM analytics (SECRT-2730, SECRT-2979). All are sent server-side
for every user, whatever their cookie consent, like every backend event. The
event names are PostHog's own, not the analytics plan's.

Each AutoPilot reply is one trace, whose id is the turn id of the reply
(`$ai_trace_id`). An expert subtask or sub-session the reply spawns joins the
same trace. No event carries a tool's input or output, or an error message:
they can hold Gmail or Drive content (Google Limited Use).

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `$ai_generation` | OpenRouter Broadcast | live | set by OpenRouter from the request (`backend/copilot/llm_attribution.py`): `distinct_id` = the request's `user` (the platform user id), `$ai_session_id` = its `session_id` (the chat session id), `$ai_span_name` = `trace.generation_name` (`copilot-title`, `copilot-sdk`, `copilot-baseline`, `onboarding-greeting`), `$ai_trace_id` = `trace.trace_id` (the reply's trace: the id of the executor turn that made the call, or for a subtask the trace of the turn that spawned it, so all calls behind one reply share it; absent for a call made outside a turn), `metadata_environment` (`local`, `dev`, `prod`), `metadata_impersonated`, `metadata_turn_origin` (what started the turn that made the call: `chat`, `scheduled`, `spawned`, `automation` (a workflow's AutoPilot block) or `system`; a reply's own calls match its `$ai_trace` `turn_origin`, a subtask's calls carry the subtask's, as on its `$ai_span`; absent for a call made outside a turn); `metadata_revision` (the deployed build's git sha, `config.sentry_release`) when it is set; `metadata_prompt_name` (`copilot-prompt`, or `brain-dump-greeting` on the greeting), `metadata_prompt_version` (the PostHog version; absent when the copy in code was used) and `metadata_prompt_source` (`posthog`, `code`) on the turns' calls and the greeting, not the title call (`docs/engineering/managed-prompts.md`); model, tokens, cost and latency from OpenRouter | An AutoPilot LLM call goes through OpenRouter: a session title, an SDK turn (main agent, sub-agents and the CLI's compaction, via `CLAUDE_CODE_EXTRA_BODY`) or a baseline turn. The onboarding greeting's call too (`onboarding-greeting`, `api/features/onboarding_dump/intro.py`). |
| `$ai_metric` | backend | live | `$ai_metric_name` (`user-feedback`, `copy`, `work_check`, `otto_mistake`), `$ai_metric_value` (`1` thumbs up or copy, `0` thumbs down; a work check is `0` bad, `1` okay, `2` great; a mistake is `0`), `$ai_session_id` and `chat_session_id` (the chat session id), `message_id` (the reply's row id), `message_sequence`, `feedback_id` (the stored rating), `impersonated`; `$ai_trace_id` when the reply row records its trace (`ChatMessage.traceId`, replies written since SECRT-2979); `$ai_feedback_text` when a thumbs-down has a comment; `reason` when a work check or mistake card has a picked option | A reply is rated (`POST /api/chat/sessions/{id}/feedback`, `copilot/feedback.py`). Rating a reply again sends another event; the latest per `feedback_id` stands. |
| `$ai_trace` | backend | live | `$ai_trace_id` (the turn id), `$ai_span_name` = `copilot-turn`, `$ai_session_id` and `chat_session_id`, `$ai_latency` (seconds), `$ai_is_error`, `$ai_error` (the error code, when failed), `turn_id`, `outcome` (`completed`, `cancelled`, `failed`), `engine` (`sdk`, `baseline`, ...), `turn_origin` (`chat`, `scheduled`, `automation` for a turn a workflow's AutoPilot block started, `system`; `spawned` on a subtask's span), `tool_call_count`, `impersonated`, `$ai_prompt_name` (`copilot-prompt`), `$ai_prompt_version` (the PostHog version of the system prompt the turn started on; absent when the copy in code served it), `prompt_source` (`posthog`, `code`), `surface: onboarding_interview` on a turn of the typed onboarding interview (absent for every other chat) | A reply's turn ends, if it reached its engine (`copilot/turn_tracing.py`, `copilot/ai_spans.py`). A redelivered turn sends it again under the same event uuid (dedup key = the turn id), so PostHog keeps one; likewise a subtask's span. |
| `$ai_span` | backend | live | `$ai_trace_id`, `$ai_span_id`, `$ai_parent_id`, `$ai_span_name`, `$ai_session_id` and `chat_session_id`, `$ai_latency` (seconds), `$ai_is_error`, `impersonated`. A **tool call**: `$ai_span_name` = the tool's name, `tool_call_id`, `cancelled` (platform tools) or `builtin` (the SDK CLI's own tools, sub-agents' calls included; the high-volume lookups `TodoWrite`, `Read`, `Glob`, `Grep`, `LS` and `NotebookRead` get no span, and no built-in gets one with `CHAT_POSTHOG_BUILTIN_TOOL_SPANS=false`), `$ai_is_error` true when it raised, a gate refused it or it answered with an error, but not when it stopped for an approval card or a sign-in, `$ai_error` = the exception's type name when a platform tool raised (never its message); its parent is the turn (the trace root, or the subtask's span) or the tool that called it. A built-in tool's span is parented to the turn, not to the `Task` span of the sub-agent that called it. A **subtask**: `$ai_span_name` = `copilot-subtask`, `$ai_span_id` = its turn id, parent = the spawning tool's span, which its envelope keeps, so a child that waited in the turn queue or a subtask woken by an approval stays in the trace and under the span its spawner gave it (the trace root for one queued or held before this was recorded), `depth`, plus the `$ai_trace` turn properties (`$ai_prompt_name`, `$ai_prompt_version` and `prompt_source` among them), with `turn_origin` = `spawned` (or `scheduled` when the subtask's own turn runs unattended) | A platform tool call ends (`BaseTool.execute`, both engines), an SDK built-in tool call ends (Pre/PostToolUse hooks), or a spawned turn ends. |

What joins them:

- **Person.** A generation's `distinct_id` and a rating's are both the
  platform user id, the id every other event and `posthog.identify` use, so
  both land on the person with their product events and replays.
- **Chat.** `$ai_session_id` is the chat session id on both, so a chat's
  generations and its ratings group in the Sessions tab and join on it.
  `message_id` says which reply was rated.
- **Reply.** `$ai_trace_id` is the reply's turn id on its generations, its
  spans, its `$ai_trace` and its ratings, so they form one trace.
  Generations sit at the trace's top level: Broadcast has no field for a
  generation's parent span, so a subtask's model calls are not nested under
  its span.
- **Environment.** OpenRouter forwards our `trace` keys as `metadata_<key>`,
  so a generation's environment is `metadata_environment`, not the
  `environment` base property; `$ai_metric`, `$ai_trace` and `$ai_span` have
  both base properties as usual. Likewise the build is `metadata_revision` on
  a generation; the backend's events set no build property of their own and
  carry only the base properties our PostHog client adds to every event.
- **Impersonation.** A turn or rating an admin made while impersonating the
  user (`X-Act-As-User-Id`) is still sent, as the user, with
  `metadata_impersonated` / `impersonated` true, so it can be filtered out.
  The mark is kept for a turn queued behind the running-turn cap and for
  sub-sessions such a turn starts. A follow-up sent while a turn runs takes
  that turn's mark, and an engine-switch continuation or an approval wake
  starts unmarked.

Calls that skip OpenRouter never reach Broadcast and have no
`$ai_generation`: direct Anthropic and Claude Code subscription deployments,
a user's connected Codex account and the local transport. Auxiliary calls
that are not attributed yet (the baseline path's context compaction, the
action gate's classifiers, web search, Graphiti memory) send no user or
chat, and none had reached PostHog by 18 Nov 2026: every `$ai_generation`
in the production project from the past 60 days had both (the check is in
[`privacy-objections.md`](privacy-objections.md), step 5).

## MCP server

How AI clients (Claude, ChatGPT, Cursor, Claude Code and others) use the
platform's MCP server (`/api/v2/mcp/`), in PostHog's MCP Analytics
(SECRT-3867). PostHog's SDK (`posthog.mcp`, wired in
`backend/api/external/v2/mcp_analytics.py`) sends them, server-side for every
user, like every backend event. The event names are PostHog's own.

- **Client.** A client of the server's own, not the shared one, because the
  7.x SDK labels everything its client sends as MCP's, feature flag requests
  included. It carries `revision` like every backend client, and the server
  adds `environment` and `source: mcp_server`.
- **Person.** `distinct_id` is the platform user id of the credential (API
  key or OAuth access token) that made the request, read from that request,
  not from the SDK's per-session identity. A request with no user sends
  nothing.
- **Content.** An event is sent with the properties in the table below, the
  base properties and the client's own markers (`$lib`, `$lib_version`), and
  nothing else (`SENT_PROPERTIES`, `CLIENT_PROPERTIES`). The list is applied
  when the SDK hands the event over and again as the client queues it, after
  the client has merged in anything of its own, such as a PostHog context
  tag. Everything else is removed before sending, including a tool's arguments
  (`$mcp_parameters`), its result (`$mcp_response`), error text
  (`$mcp_error_message`), agent intent (`$mcp_intent`), exception frames
  (`$exception_list`) and any property a later SDK adds until it is listed.
  The SDK's exception events are off. Its `context`, `llm_model` and
  `conversation_id` tool parameters are off, so clients see the server's
  tools and results unchanged.
- **Session.** The server is stateless, so the SDK mints a session at
  `initialize` and returns it in the `Mcp-Session-Id` header, and a client
  that sends it back keeps one `$session_id` across requests. A client on
  protocol 2026-07-28 sends no `initialize`, so its events carry no
  `$session_id`: the 7.x SDK would give every such caller the same
  process-wide one (`for_user` drops it).

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `$mcp_initialize` | backend (MCP Analytics SDK) | live | `$mcp_client_name`, `$mcp_client_version`, `$mcp_client_user_agent`, `$mcp_protocol_version`, `$mcp_server_name`, `$mcp_duration_ms`, `$session_id`, `$mcp_server_build` (the deployed build's git sha) when set | A client sends `initialize`. A client on protocol 2026-07-28 sends none, so this never fires for one, and its other events carry no `$session_id`: counting clients from this event leaves those out. |
| `$mcp_tools_list` | backend (MCP Analytics SDK) | live | `$mcp_listed_tool_names` (the tools the credential's permissions allow), `$mcp_is_error`, `$mcp_duration_ms`, client and session as above | A client lists the tools. |
| `$mcp_tool_call` | backend (MCP Analytics SDK) | live | `$mcp_tool_name`, `$mcp_is_error` (also true for a call the server refused, such as a missing permission), `$mcp_error_type` (the exception's class, never its message) when it failed, `$mcp_input_keys` (the names of the arguments sent, not their values), `$mcp_duration_ms`, client and session as above | A tool call ends. |

## Feedback prompts

Sent server-side for every user, whatever their cookie consent. An admin
acting as a user sends none.

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `feedback_prompt_shown` | backend | live | `prompt_id`, `kind` | A prompt's limit allows it and the app or Otto claims it (`POST /api/feedback-prompts/claim`, `copilot/tools/feedback_prompts.py`). |
| `feedback_prompt_answered` | backend | live | `prompt_id`, `kind`, `reason`, `note`, `score` | A tap on a page-level prompt is saved (`PATCH /api/feedback-prompts/{id}`). Each tap sends another event; the latest per `prompt_id` stands. Work checks and mistake cards send `$ai_metric` instead. |
| `otto_mistake_flagged` | backend | live | `$ai_session_id` and `chat_session_id`, `prompt_id`; `$ai_trace_id` when the turn has one; `reason` when the user's message already said what went wrong (then no card asks); no conversation content | Otto calls `flag_mistake`, at most once per chat, on every surface including chat platforms. |

## Experiments

| Event | Sender | Status | Required properties | Fires when |
| --- | --- | --- | --- | --- |
| `$feature_flag_called` | browser (posthog-js), backend (posthog-python) | live | set by PostHog | A PostHog flag is read (`useExperiment`), or the backend evaluates a flag in `EXPERIMENT_FLAGS` through PostHog (not when an override sets it, or with no PostHog client): `chat-connection-upsell`, when it decides whether someone on the hosted app whose plan doesn't include ChatGPT (below Max) sees ChatGPT as a locked connection; and `copilot-gate-judge`, when a judge is about to decide a call for the enforcing action gate, except where commands run on the person's own computer and in a chat that another chat gave work to: the gate's own judge decides there. |
| `chunk_reload_triggered` | browser | live | `surface` (`unhandled_rejection`, `error_boundary`), `kind` (`chunk_load`, `missing_module`), `path` | Ops signal: a tab on an older build could not load a code chunk after a deploy (`ChunkLoadError`, `kind: chunk_load`), or its webpack runtime was asked for a module its build never had (`TypeError` reading `call`, `kind: missing_module`), and the page reloaded once to pick up the current build (`lib/chunk-load-reload.ts`). At most one reload a minute per tab. Not a user action; keep out of funnels. |
| `dom_call_skipped` | browser | live | `call` (`removeChild`, `insertBefore`), `path` | Ops signal: a `removeChild` or `insertBefore` named a node that was no longer a child of the parent it was called on, so it was skipped instead of throwing and crashing the page (`lib/page-translator-guard.ts`). The expected cause is a browser page translator that replaced text React rendered, but the event does not say which caller it was: our own code calling either method on the wrong parent sends it too. At most once per page load; carries no page text. Not a user action; keep out of funnels. |

The arms of the experiments in `Experiment` (`backend/data/experiments.py`)
are also stored in the database (`analytics.experiment_assignment`), so those
can be read in PostHog and Looker alike. A flag in `EXPERIMENT_FLAGS`, such as
`chat-connection-upsell`, stores no arm: read it in PostHog.

## Person properties

The backend keeps these on the person (distinct id = platform user id) with
a `$set` event (`PostHogEvent.SET_PERSON_PROPERTIES`), sent from
`backend/data/posthog_lifecycle_sync.py` after signup, every Stripe
subscription sync (except a cancel made by an account deletion, whose person
the erasure deletes) and every tier write outside one
(`credit.set_subscription_tier`, the admin's `rate_limit.set_user_tier`), and
by a daily sweep at 04:15 UTC. The 6-hourly tier sweep sends nothing itself:
its users all have a Stripe customer, so the daily sweep brings their persons
up to date. The lifecycle events above mark the moment
something happens; these properties hold the person's current state, so a
cohort or breakdown can filter on them without replaying events.

| Property | Value |
| --- | --- |
| `subscription_status` | One of the values below. Worked out from the current trial and Stripe state, never from the last event received. |
| `signup_at` | When the user row was created. |
| `trial_started_at` | When the trial started. |
| `subscription_started_at` | When the person first became a paying subscriber: the earliest start of any paid subscription, kept across a resubscribe after a gap. For a converted trial, the conversion (its first successful charge), not the trial start. |
| `subscription_canceled_at` | When the current or last paid subscription was canceled, while `subscription_canceled` or `subscription_ended`. |
| `subscription_ended_at` | When it ended, while `subscription_ended`. |
| `subscription_tier` | The plan tier as stored (`User.subscriptionTier`): `NO_TIER`, `TRIAL`, `PRO`, `MAX`, `BUSINESS` (Team), `ENTERPRISE`, or the legacy `BASIC`, the same values as the events' `subscription_tier` and `chat_blocked.tier`. It is the plan the account is on, not proof of payment (an admin grant is a tier too; `subscription_status` says who pays); the usage limits treat a `TRIAL` whose trial has ended as `NO_TIER` until Stripe's trial-end update moves the stored tier. Break any event down by it, `chat_blocked` included, to split it by plan (SECRT-3411). The event property of the same name on `plan_selected`, `checkout_started`, `trial_offer_viewed` and `trial_started` is the plan picked or offered, not the person's plan: pick the person property in a breakdown. |

Dates are ISO-8601 UTC strings of the lifecycle moment, not of the sync. A
date that doesn't apply to the current status is `$unset`, never sent as
null.

`subscription_tier` is also set at every sign-in of an existing account
(`POST /api/auth/user`), from the stored row. That reaches accounts the daily
sweep doesn't cover (no Stripe customer and no trial, such as an admin grant
or a signup on `NO_TIER`) before their tier next changes, and repairs a sync
PostHog never got. A tier change that lands during a sign-in can be
overwritten by the sign-in's older read until the next sign-in or sync. `poetry run python
scripts/backfill_posthog_lifecycle.py --send --all-users` sets it on everyone
at once. A person property is the value now, not at the time of the event:
a breakdown of last month's events by it shows each person's current plan.

`subscription_status` counts only **paying** subscribers as `subscribed`
(SECRT-2795). First match wins:

| Value | Meaning |
| --- | --- |
| `subscription_canceled` | A live paid subscription set to cancel; active until the period ends. |
| `subscribed` | A live (`active`) paid subscription. |
| `trial_canceled` | A running trial set to cancel (keeps access until its end, back to `in_trial` on resume), or a trial that ended unpaid because the user canceled it. |
| `in_trial` | A running trial, ours or a Stripe-native one; includes the hour between the trial's end and its first charge. |
| `payment_failed` | The latest paid subscription is `past_due` or `unpaid`, or a trial's first charge failed and Stripe is still retrying it. Access is lost meanwhile. |
| `subscription_ended` | Has paid before, and no paid subscription is live. |
| `trial_expired` | A trial that ended without a payment and without the user canceling it: it ran out, or its first charge never cleared and Stripe gave up. |
| `signed` | Anything else, including a signup that never started a trial, and a former payer now on a free (fully discounted) subscription, who keeps `subscription_started_at`. |

- **Paid** means the subscription charges something. A subscription whose
  discounts take the whole price (a 100% coupon, or an amount off at least the
  price, on the subscription or on the customer) is not paid: it never makes
  anyone `subscribed`, `subscription_canceled` or `subscription_ended`, and
  its start is not a paid start. Neither is one whose only invoice so far
  charged nothing (a 100% coupon for the first period, which Stripe takes off
  the subscription once that invoice is made). A partial discount is paid. A
  full discount that ends (a repeating coupon) makes the subscription paid
  from then on. Stacked discounts apply one after another, in Stripe's
  order. A customer's discount counts only from its start, so a coupon given
  later doesn't make an older subscription free. Someone who paid before and
  now has a live free subscription (another one, or the same one given a
  coupon after it first charged) is `signed` (not `payment_failed` or
  `subscription_ended`), keeping their first paid start.
- **The status does not read the plan tier.** An admin-granted plan
  (ENTERPRISE, BUSINESS or any other) with no paid Stripe subscription is
  `signed`; one who pays through Stripe is `subscribed` by the usual rule.
  The tier is `subscription_tier`, beside it.
- **The user canceled** a trial when it was set to cancel, or canceled on
  request without a comment of ours (a comment the customer typed in the
  billing portal still counts as theirs). Our own cancels (after a failed
  payment, of a rejected trial, of a replaced plan) carry a comment starting
  `autogpt:` or `autogpt_trial:`, and Stripe giving up on the first charge
  says `payment_failed`: both are `trial_expired`.

MailerLite's `subscription_status` and its `*_date` fields hold the same
values by the same rules: both come from one mapping
(`backend/data/posthog_lifecycle.py`). Each lifecycle sync queues them for
MailerLite as well (`backend/notifications/lifecycle_audience.py`), written
only into a subscriber MailerLite already has and only when they differ. The
daily sweep is PostHog only, so nothing corrects MailerLite on a schedule: a
sync that failed before it was queued, or two syncs from different pods queued
out of order, leave it stale until the user's next sync. `poetry run cli
mailerlite-backfill --fields-only --apply --yes` (after its dry run) catches
MailerLite up. MailerLite holds days, not moments.

The role picked in the onboarding wizard is set with a `$set` of its own when
the profile is submitted at the Preparing step (`POST /api/onboarding/profile`,
`product_analytics.set_onboarding_role`), so funnels and retention can be split
by role. Someone who left the wizard before Preparing has neither property.

| Property | Value |
| --- | --- |
| `onboarding_role` | The pick, as labelled in the wizard: `Founder / CEO`, `Operations`, `Sales / BD`, `Marketing`, `Product / PM`, `Engineering`, `HR / People` or `Other`. |
| `onboarding_role_other` | What was typed after picking `Other` (trimmed, at most 100 characters); null for any other pick. |

The pick is kept on `UserOnboarding`, not read back from the AutoPilot
business understanding, whose copy AutoPilot rewrites. `poetry run cli
onboarding-role-backfill` sets both for earlier accounts with `$set_once`, from
exact picks only: any other stored value may be `Other`'s text or a rewrite,
so it is left unset. MailerLite gets the same values as `role` and
`role_other`.

The fields GTM segments checkout openers on in MailerLite are on the person
too (SECRT-2895, `backend/notifications/posthog_audience.py`). They are worked
out by the same code (`audience_enrichment.checkout_fields`) and named as in
MailerLite, except the checkout open, which is a moment here and a day there.
Every account gets `email_type`, `signin_method` and `is_internal` (PostHog
only) at signup. Every checkout opener gets the MailerLite fields from the
checkout routes and the completed-checkout webhook. Unlike
MailerLite, PostHog also gets accounts that opted out of marketing or that a
signal places in Iran or Russia: it is analytics, not marketing.

| Property | Value |
| --- | --- |
| `email_type` | `business`, `personal` (a webmail provider) or `education`. |
| `is_internal` | `true` for our own team (an admin or an `@agpt.co` email), else `false`; see [Our own team and impersonation](#our-own-team-and-impersonation). Every account, not only openers. |
| `signin_method` | `google` or `email`; `google` wins for an account that has both. |
| `checkout_opened_at` | When the account first opened Stripe checkout. |
| `country` | The country's English name, from the strongest source seen (see `country_source`). |
| `country_code` | The same country as an ISO 3166-1 alpha-2 code. |
| `country_source` | `stripe` (the billing address), `ip` (the visitor's IP country at checkout) or `timezone` (the browser's). |
| `exclude_de_at` | `yes` when any signal points at Germany or Austria, else `no`. |

MailerLite reads the subscriber before each write so it never makes a value
worse; PostHog can't be read on the way, so `$set_once`, which only fills in
what the person doesn't hold yet, keeps the same rules. The first open stays.
`exclude_de_at` `yes` is set and `no` only filled in, so it never goes back to
`no`. A billing country is set, so it always wins, and an IP or timezone
country is only filled in, so it never replaces one. The one difference:
PostHog keeps the first IP or timezone country it gets, where MailerLite moves
on to a later IP country. `poetry run cli
posthog-audience-backfill` sends them for earlier accounts, by the same rules,
from Stripe's first Checkout Session (set outright, since Stripe holds every
open) and its billing country or else the browser's timezone. An IP country is
never backfilled, since it was never stored.

The visitor's Cookiebot answer for marketing cookies is on the person too, so
PostHog's "Meta Ads Conversions (AutoGPT Ads)" destination forwards
`signup_completed`, `trial_started` and `trial_converted` only for people who
allowed marketing (its filter: person property `marketing_consent` equals
`true`). Only the platform's own Cookiebot answer counts: the banner on
platform.agpt.co. The marketing site's answer stays on agpt.co.

| Property | Value |
| --- | --- |
| `marketing_consent` | `true` when the account's browsers allowed Cookiebot's marketing category, `false` when they didn't; absent until a signed-in browser has answered. |

- **Who sends it:** the backend, never the browser's PostHog, so it is
  recorded whatever the visitor said about analytics. The browser reports its
  answer to our backend: with `POST /api/auth/user` at sign-up and sign-in,
  and with `POST /api/auth/user/cookie-consent` once a page knows the user and
  whenever the answer changes (`src/services/consent/useReportMarketingConsent.ts`).
  The backend keeps it on `User.cookieMarketingConsent`, with the answer's
  time on `cookieMarketingConsentAt`, and sends a `$set` when the value
  changes and again at every sign-in, so a sign-in puts right a `$set`
  PostHog dropped (`backend/data/cookie_consent.py`).
- **The forwarded events carry it themselves.** `signup_completed` has
  `$set: {marketing_consent}` from the signing-up browser. `trial_started` and
  `trial_converted` re-assert the stored value, read as each is sent, and
  `false` when it can't be read within 5 seconds. PostHog
  takes an event's person properties from its own `$set`, so these events are
  right whatever order PostHog processes events in.
- **What each answer records:**
  - marketing allowed: `true`;
  - declined, or statistics only: `false`;
  - Cookiebot asking again over an answer it no longer accepts: `false`, given
    when the page first saw it ask;
  - Cookiebot's `-1`, for a visitor outside every region it asks in, who never
    sees a banner: `true`, without a time, so it never undoes a decline;
  - nothing while the answer is pending, without a Cookiebot domain group
    (self-hosted installs), or while an admin acts as the user.
- **Answers from several browsers settle biased to false.** A `true` replaces
  a stored `false` only when the visitor gave it after that `false` (Cookiebot's
  `utc`). A `false` always replaces a stored `true`, even one dated after it:
  a browser clock running behind can date a newer decline earlier, and a
  withdrawal must never be lost. A `false` without a time counts as given now. A time in the future, from a
  browser clock ahead of the server's, counts as none, so such an accept never
  undoes a decline. An old accept on a laptop can't undo a newer decline on a
  phone.
- **Existing accounts** get it on their next signed-in page load on the
  platform. Nothing can backfill it, since the answer lives in the browser.
  Accounts that never sign in again, and the mobile app's users, never get it,
  so the filter leaves them out.

## Removed

No longer sent (SECRT-2722, SECRT-2723). The names stay reserved: the pin tests fail if
one comes back, because reusing it would splice a different action onto the
history PostHog already holds.

| Event | Was sent by | Read instead |
| --- | --- | --- |
| `subscription_trial_checkout_started` | browser | `checkout_started` with `checkout_kind: trial`, sent by the backend once the trial's Checkout session exists; `surface` is the same `onboarding` / `billing`. `trial_offer_version` is dropped; `trial_started` carries it. |
| `hire_completed` | backend | `expert_hired` (same hire; it now also skips idempotent re-hires). |
| `hire_flow_completed` | browser | `expert_hired` with `surface: expert_page`. `elapsed_ms` is PostHog's time to convert from `hire_started`; `voice_picked` is dropped. |
| `onboarding_expert_hired` | browser | `expert_hired` with `surface: onboarding`. |
| `expert_recommended` | browser | Gone with the onboarding hire step (SECRT-3201): the plan's team is on `plan_viewed` (`experts`). |
| `expert_recommendation_clicked` | browser | Gone with the hire step: nobody picks experts one by one any more. |
| `hire_all_clicked` | browser | `plan_experts_hired`, sent by the backend when the plan's team is hired. |
| `hire_step_continued` | browser | `onboarding_step_viewed` with `step: subscription` (the plan step) and `plan_experts_hired`. |
| `copilot_message_sent` | backend | `chat_message_sent`, which carries `message_length`. |
| `expert_run_completed` | backend | `agent_run_finished` with `expert_id` set and `is_subgraph_run: false`. |
| `finalize_latency_ms` | browser | The `finalize_latency_ms` property on `brain_dump_completed` and `transcription_failed`. |
| `voice_transcribe_latency_ms` | browser | The `transcribe_latency_ms` property on `voice_turn_sent` (and `voice_turn_dropped` with `reason: filler_or_empty`). |
| `voice_first_sound_latency_ms` | browser | The `first_sound_latency_ms` property on `voice_turn_completed`, or on `voice_turn_dropped` with `reason: interrupted` for a reply that was cut off. |
| `experiment_exposed` | browser | Nothing: `useLaunchDarklyExperiment` had no caller and was deleted. PostHog-bucketed experiments use `$feature_flag_called`. |
| `feature_flag_mismatched` | browser | Nothing: only the dual LaunchDarkly/PostHog flag backend sent it, and LaunchDarkly was removed (SECRT-2708). |
| `copilot_trigger_setup` | backend | Nothing: never sent (no caller). |
| `intro_card_dismissed`, `raise_door_clicked`, `intro_start_with_autopilot` | browser | Nothing: declared, never sent. |
| `capability_card_viewed`, `capability_cards_completed`, `capability_cards_skipped` | browser | `first_run_tour_step_viewed`, `first_run_tour_completed` and `first_run_tour_skipped` (SECRT-3149): the four concept cards were replaced by the walkthrough over the real UI. |

## Renamed

Renamed once to the analytics plan's names (SECRT-2722). The old names are
reserved like removed ones; an insight on the old name must be pointed at the
new one.

| Old name | New name | Filter to keep the old meaning |
| --- | --- | --- |
| `run_agent` | `agent_run_started` | `expert_id` is not set |
| `run_expert` (`kind: workflow_run`) | `agent_run_started` | `expert_id` is set |
| `run_autopilot` | `chat_message_sent` | `expert_id` is not set |
| `run_expert` (`kind: chat_turn`) | `chat_message_sent` | `expert_id` is set |
| `agent_run_completed` | `agent_run_finished` | `status = completed` |
| `agent_run_failed` | `agent_run_finished` | `status = failed` |
| `copilot_tool_called` | `chat_tool_called` | — |
| `copilot_library_check_outcome` | `chat_library_check_outcome` | — |
| `copilot_agent_run_success` | `chat_outcome` | `outcome_type = agent_run_success`. Dry runs no longer count; `graph_name` is dropped. |
| `copilot_agent_scheduled` | `chat_outcome` | `outcome_type = schedule_created` and `target = agent`. `graph_name` and `schedule_name` are dropped. |
| `copilot_followup_scheduled` | `chat_outcome` | `outcome_type = schedule_created` and `target = followup`. `chat_session_id` is now the chat that scheduled it; the destination is `target_chat_session_id`. |
| `subscription_trial_offer_viewed` | `trial_offer_viewed` | — |
| `subscription_trial_started` | `trial_started` | — |
| `subscription_trial_ending` | `trial_ending` | — |
| `subscription_trial_canceled` | `trial_canceled` | — |
| `subscription_trial_resumed` | `trial_resumed` | — |
| `subscription_trial_converted` | `trial_converted` | — |
| `subscription_trial_ended` | `trial_ended` | — |
| `subscription_trial_payment_failed` | `payment_failed` | — (only trial conversion charges send it today) |
| `subscription_upgraded` | `subscription_changed` | `change_type = upgrade` |
| `subscription_payment_success` | `payment_succeeded` | — |
| `credit_topup_success` | `topup_completed` | — |
| `subscription_tier_reconciliation_discrepancy` | `subscription_tier_reconciled` | — |
| `feature_flag_mismatch` | `feature_flag_mismatched` | — (not in the analytics plan; renamed to the `object_action` past-tense form before it reached production) |

### Renamed properties

Renamed in the same release as the events, to the analytics plan's envelope,
so filters and breakdowns break once. Values are unchanged unless noted.

| Old property | New property | On |
| --- | --- | --- |
| `session_id` | `chat_session_id` | `chat_message_sent`, `chat_tool_called`, `chat_outcome`, `chat_library_check_outcome`, `schedule_created`, `schedule_fired` |
| `target_session_id` | `target_chat_session_id` | `chat_outcome` (`target = followup`) |
| `trigger` | `via` | `agent_run_started`, `agent_run_finished` |
| `trigger_ref` | `via_ref` | `agent_run_started` |
| `surface` (`chat`, or the bot platform) | `origin` (`web`, or the bot platform) | `chat_message_sent`. The plan's `origin` is the channel. |
| `origin` (`interactive`) | removed | `chat_message_sent`. Automation turns are not sent, so it was always `interactive`. |

## Differences from the analytics plan

Left for follow-up changes, so this list and the plan can be compared line by
line:

- **Events the plan folds into others keep their names until that change.**
  The brain-dump events (`brain_dump_*`, `transcription_failed`,
  `later_dump_completed`) and the wizard's `intro_path` become properties
  of `onboarding_step_viewed` /
  `_completed` / `_skipped` / `_back`. Spoken turns (`voice_turn_sent`)
  become `chat_message_sent` with `input_mode: voice`.
- **`subscription_changed` covers upgrades only.** The plan also counts
  cancellations and downgrades there; `subscription_cancellation_scheduled`
  and `subscription_ended` stay separate events.
- **`chat_blocked` covers every surface, not only the chat.** The plan's
  `reason` (`usage_limit`, `rate_limit`) is kept, and `limit`, `outcome` and
  `surface` say which limit stopped what, and where: a schedule, a chat bot
  or a block refused by the same limit is the same event.
- **`chat_outcome` has two outcome types.** Only `agent_run_success` and
  `schedule_created` have an emitter. `agent_created`, `trigger_setup`,
  `artifact_created`, `file_produced` and `answer_only` do not.
- **Plan events we do not send yet** (`signup_started`, `chat_session_started`,
  `chat_response_completed`, `screen_viewed`,
  `screen_engaged`, `milestone_reached`, the builder and library families,
  `email_sent`, ...) come with the plan's phases, not with this list.
- **`email_delivered` instead of the plan's `email_sent`.** Postmark's
  webhook reports that the receiving server accepted the email, which is
  delivery, not sending. `email_sent` stays free for the send itself.
- **Events the plan has no name for keep their own**, e.g.
  `integration_connected`, `schedule_created`, `hire_started`,
  `billing_portal_opened`, `marketing_opted_out`, `tour_*`,
  `tab_intro_*`, `voice_*` and `credential_*`. `briefing_opened` is the
  briefing shown on home, a different action from the plan's
  `briefing_opened_in_chat`.

## Events not in the constants modules

These are sent by PostHog or a third party, not by our code, and are listed
so nobody adds a duplicate:

- `$pageleave`, `$autocapture`, `$identify` and `$feature_flag_called`:
  posthog-js (`capture_pageleave` and `autocapture` are on).
- `$ai_generation`: OpenRouter Broadcast, for every AutoPilot LLM call that
  goes through OpenRouter with the user attached (see
  [LLM analytics](#llm-analytics)).
- `$mcp_initialize`, `$mcp_tools_list` and `$mcp_tool_call`: PostHog's MCP
  Analytics SDK, for the MCP server (see [MCP server](#mcp-server)).
