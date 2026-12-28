# Journeys

A journey is a Playwright spec that walks one real user flow end to end and
asserts what must be true afterwards: the run reached COMPLETED, the Library
shows it, the balance moved by exactly the cost. Smoke specs
(`*-happy-path.spec.ts`) check that pages work; journeys check that the
product does what the user expects.

## Conventions

- **File name:** `src/playwright/journeys/<area>-journey.spec.ts`. Only files
  matching `*-journey.spec.ts` run, and only in the journeys config.
- **Import `test` and `expect` from `./fixtures`**, never from
  `@playwright/test` or `../coverage-fixture`. That gives every journey:
  - **The guard.** The test fails if the browser sees an API response of 400
    or more (`/api/...`), an uncaught page error, or a `console.error`. The
    failure lists each one with its URL, status and the start of the body.
    A journey that provokes an error on purpose declares it:
    ```ts
    test.use({
      expectedResponses: [{ status: 401, url: "/api/proxy/api/auth/user" }],
    });
    ```
    Give `test.use` one entry, with a RegExp `url` to cover several URLs:
    Playwright reads a list of two or more as a fixture's `[value, options]`
    pair, so the guard gets the first entry instead of a list and throws.
    App-wide noise that is reviewed and harmless goes in `KNOWN_BENIGN` in
    `guard.ts`, with its reason. A real bug never goes there: if the guard
    catches one, that's a finding. Report it, and fix it or pin it (see
    **Known bugs**). The one exception is an open bug that shows only now
    and then (see **Intermittent bugs**): the guard notes its errors
    instead of failing on them.
  - **Hosted flags.** The frontend serves the values in `hosted-flags.json`
    (see below). Change single flags per journey with
    `test.use({ flagOverrides: { "<flag>": value } })`; the rest keep their
    hosted values.
  - **`journeyUser`.** Ask for it to get a brand-new user who is signed in and
    has finished onboarding. With credits on, finishing onboarding grants the
    onboarding credits. With `PLAYWRIGHT_JOURNEY_TIER` set (CI: `PRO`), the
    user also gets that plan without Stripe (`subscription-tier.ts` writes the
    tier to the stack's database: a paid tier with no Stripe customer, the
    same shape as an admin grant), so the hosted paywall lets them run agents.
    A journey about buying a plan opts out with
    `test.use({ grantJourneyTier: false })`: its user starts with no plan,
    as a new hosted user does (`subscription-journey.spec.ts`).
    A journey never shares a user with another one and never depends on CI's
    seeded accounts.
  - **No out-of-credits prompt.** The day's prompt counts as already shown
    (`coverage-fixture.ts`), so it never opens over the page, for example once
    a team organization with an empty balance is active. A test about that
    prompt sets `test.use({ topUpPromptOpens: true })`
    (`signup-onboarding-first-journey.spec.ts`).
- **More than one person.** Give each other person (an admin, a second user)
  a fixture of their own in a local `test.extend`, made with `asAnotherPerson`
  from `./fixtures`: it signs up a new user in a browser context of their own
  that gets the journey context's user agent, flags and first-visit prompts,
  with a guard of its own, and closes it after the test. `grantAdminRole`
  (`admin-role.ts`) makes one an admin; it writes the stack's database, so
  skip with `adminGrantUnavailable()` where that can't be reached.
  `marketplace-journey.spec.ts` does all of this.
- **Undo what you change on the stack in a fixture's teardown,** not in a
  `finally` in the test's body: Playwright abandons the body when the test
  times out, but still tears its fixtures down. Wrap `provide()` in
  `try`/`finally`, as the admin fixtures in `marketplace-journey.spec.ts` and
  `route-crawl-journey.spec.ts` do; otherwise a long-lived stack keeps a
  journey user as a platform admin. Name the callback `provide`: ESLint's
  rules-of-hooks fails `use(...)` inside a named fixture.
- **Make your own data.** Build or import the agents you need inside the
  journey. Name things uniquely (`Date.now()` suffix).
- **Assert invariants, not DOM trivia.** Use web-first assertions
  (`toBeVisible`, `expect.poll`); no fixed sleeps. When the UI and the API
  should agree, check both.
- **Known bugs.** A journey that finds an open bug keeps running in CI,
  pinned to it:
  - File the issue and add it to the test's details:
    `{ annotation: { type: "issue", description: "<issue URL>" } }`.
  - Call `pinKnownFailure("#<n>: <what goes wrong>", "<check message>")`
    (`known-failure.ts`) right before the one check the bug breaks, and pass
    the message it returns to that check. Every check that must still pass
    goes above it.
  - CI accepts the test only if it fails once, on that check: it must
    report exactly one error, with that check's message
    (`.github/scripts/validate_playwright_json.py --allow-known-failures`). A
    cleanup in `finally`, the guard at teardown or a soft check failing as
    well fails the run, and so does the check starting to pass. When the fix
    lands, drop the pin.
  - One pin per test, and a one-line check message.
  - The check must fail as an assertion, not by timing out. Give it a timeout
    well inside the test's.
- **Intermittent bugs.** An open bug that shows only now and then, on runs
  where nothing else changed, can't be pinned: CI accepts a pinned test only
  if it fails every run. It goes in `INTERMITTENT_BUGS`
  (`intermittent-bugs.ts`) with its issue, the pages it has been seen on
  and a pattern matching its error, if all three hold: its issue is open,
  it is intermittent, and no visit shows it every time, so no test can pin
  it with `test.fail`. A bug that shows every time is pinned instead.
  - **Only the pages it has been seen on.** `pages` is matched against a
    page's path, without its query or hash, and anchored at both ends, so
    `/build` covers `/build?flowID=…` but not `/builder`. The same error on
    any other page, or on one the guard can't put down to a page, still
    fails: a new bug can throw the same message, and catching it is what
    the guard is for. When the bug shows on another page, add that page,
    with the run or job it showed in, beside the others in the entry. Never
    widen `pages` to cover every page.
  - The guard then notes a page error or `console.error` that matches, on
    one of those pages, instead of failing, in every browser it watches:
    the journey's own, each `asAnotherPerson` one, the run-sharing
    journey's visitor and each page the route crawl opens. The note is an
    annotation, `known bug seen`, with `#<issue> on <path>: <error>`, so the
    report still shows each one. The guard notes reports, one note each,
    from whichever tab: an error the browser reported both as a page error
    and as a `console.error` would make two. A hydration error is reported as
    a page error alone (Next's production build hands it to `reportError`),
    so each note of one is one occurrence.
  - A note is not an error, and CI's report validator counts only errors: a
    pinned test that also notes one still fails on its pin alone, and a note
    excuses no other error.
  - The list holds open bugs only. The guard's and the crawl's tests don't
    depend on it: they note an example entry, #16925's former one
    (`__tests__/example-intermittent-bug.ts`).
- **Keep each journey under ~60 s.** The test timeout is 90 s.
- **Reuse page objects** from `../pages/` and helpers from `../utils/`. Put
  helpers only journeys need (credits, users) in this folder.
- **Costs:** read them from the ledger (`credits.ts`), not by diffing the
  balance alone. Onboarding rewards (e.g. +100 for a first Library run) land
  mid-journey.

## The route crawl

`route-crawl-journey.spec.ts` opens every page in `src/app` as the person it
is for, each in a tab of its own watched by the guard on that tab alone
(`watchPageForUnexpectedErrors`), and fails with each page that didn't load
cleanly and why. A session's tabs share a browser context. Before checking a
page, the crawl waits, each wait capped, for its scripts to have run, its API
calls to go quiet and the browser to go idle. That is a heuristic for
"hydrated", not proof of it. A page loads cleanly when:

- the server answers it below 400;
- it ends up where it should;
- it shows content of its own;
- no error UI shows: the error card, the error page, or Next's not-found or
  exception page;
- every image under `public/`'s folders that it asks Next's image optimizer
  for exists there and is served (the crawl answers a missing one itself, so
  the server logs no error for it);
- none of its API requests stays open longer than 15 s;
- its tab has its title once the load has settled (below);
- the guard sees no failed API call, page error or `console.error`;
- at phone width, it fits the screen (below).

**The tab's title** (`tab-title.ts`). A page names its tab in Next's
metadata, or with a `<title>` it renders when only the browser knows the name
(a workflow's). Either way React puts the title in place after it hydrates,
and until then the title can still change: on a full load, React put Next's
metadata title back over one a page had set in an effect (#17588). So the
crawl waits, up to 5 s, for React to have put the document's title in place,
then checks it:

- it must be the page's title in `PAGE_TITLES` (`route-table.ts`), or the
  app's own, "AutoGPT Platform", for a page that isn't listed. A visit that
  sends the user on is checked against the page it lands on. A dynamic
  route's entry is a pattern; its sample can give the exact title;
- the page must not have named itself through `document.title`, on the page
  it lands on, unless the title it set is still there after React put
  Next's in place. That fails a page that names itself in an effect, listed
  or not: name it in its metadata instead (a `layout.tsx` beside a client
  page), or with a `<title>` on a route whose metadata has no title
  (`title: null`), as the workflow page does.

React puts Next's metadata in place at its lowest priority, after the rest
of the page has hydrated, which on a busy page can take longer than the
wait. A page whose title is right and that set none itself then passes, as
the title is the server's and React keeps it, with a "tab title not put in
place" note.

**At phone width.** A page that passed the checks above is checked again in
the same tab, resized to 390 × 844 (`phone-layout.ts`). It settles the same
way, its API quiet counted from the resize, then:

- it must not scroll sideways (`scrollWidth` at most the screen's width,
  plus 1 px). The failure names the outermost boxes past the screen's right
  edge that widen the page, and text that runs past its box;
- no visible button, link, input, select, textarea or `[role=button]` may
  run off the screen sideways, or be cut off by a box that clips its
  overflow, past where scrolling that box reaches. One that is off screen but
  can still be tabbed to counts too.

A control inside scroll boxes is cut off only if no scroll positions of
those boxes together show it whole inside every box that clips it (and,
across, the screen). A box that can't scroll is a fixed edge, and overflow
before a scroll box's start is out of its range. The check
leaves alone a control on a carousel's slide, what a box truncating its text
with an ellipsis or a line clamp hides of an inline control such as a link,
and a control a person can't see: hidden, transparent, `aria-hidden`, inert,
or 1 px or smaller.
A cut-off control is put down to the nearest box that cuts it off, or to
the screen when no box does. Each control and box it finds is a problem of
its own, so a pin can match each one; a failure lists a page's first ten,
and the test's `pages.json` all of them. A failing page gets a screenshot at
390 px with what was found outlined, attached to its test. A visit that
lands on another page by design isn't checked, as that page is; it is noted
"unchecked at phone width", as is one whose other checks left less than 5 s
of its time, or whose phone check runs into its last second.
`phone-layout-journey.spec.ts` tests the check itself on pages made for it,
without the stack.

The pages are read from `src/app` when the tests are listed, so a new page is
crawled as soon as it exists. It is crawled signed in, or as an admin under
`/admin`. Pages for anyone are crawled signed out too. Each page is opened on
its own: the crawl answers Next's link prefetches with nothing, so the pages
a page links to aren't rendered alongside it.

A crawl starts no visit too late for it, and the test's report, to end inside
the test's timeout (`test.info().timeout`). A page it runs out of time for is
annotated "unreached page", not failed: a slow runner is no broken page. A
page it opened and found broken still fails.

- **A page that sends the user on, needs query parameters, or is public**
  gets an entry in `ROUTE_RULES` (`route-table.ts`), with the reason. Say
  where it lands, what it shows, or which error response it gets by design.
- **A page that names its tab** lists its title in `PAGE_TITLES`
  (`route-table.ts`): its visit fails otherwise, as its tab no longer says
  "AutoGPT Platform".
- **A page slow by design** sets its own time in its entry, with the reason:
  `landingTimeoutMs` to land and `visitTimeoutMs` for its whole visit, its
  phone check included. Every other page keeps the defaults, 20 s and 30 s.
  `/account-closed` (it probes the account, reloads and is sent on) and
  `/copilot/styleguide` (it renders every tool sample) do.
- **A page only some stacks serve** is `localOnly` (only a local stack, such
  as the test-data page) or `hostedOnly` (only a stack that takes payments,
  such as Billing, which a self-hosted build without payments answers with
  the not-found page). Elsewhere the crawl annotates it "page not served
  here" and doesn't open it. A page that sends the user on to one is marked
  the same.
- **A page with a dynamic segment** (`[id]`) is crawled only with data a test
  samples (`route-samples.ts`). Until it has one, the crawl annotates it
  "unsampled route" and doesn't fail. Add the sample to one of the crawl's
  tests, and the route to `DYNAMIC_ROUTES` with that test (`sampledIn`). That
  test fails unless it crawls each route `DYNAMIC_ROUTES` gives it, or says
  why it can't on this stack.
- **A page with an open bug:** add it to `KNOWN_BUGS` (`route-table.ts`):
  the page, the issue, whom it shows for, what goes wrong, and a pattern
  matching the problems it causes. The page's visit as that person is then
  left out of its group and crawled in a test of its own per bug, pinned to
  it; its visits as anyone else stay in their groups, so a bug that shows
  for them too gets a pin for each. Any other problem on the page still
  fails that test. A bug a plain visit shows only now and
  then, or a page with a dynamic segment, needs a visit that shows it every
  time, in the spec's `REPRODUCTIONS`; a hydration bug can open its page
  with the browser's clock ahead (`clockAheadMs`). A pinned test tries its
  visit up to three times, until the bug shows, so a busy runner can't make
  it pass; a try the crawl runs out of time for ends the tries, and with
  none made the test only notes the page. A bug other pages show too,
  depending on what they list, is `showsElsewhere`: their groups note it
  rather than fail on it. A test that opens a pinned page for another
  reason, as the admin Marketplace's clock test does, notes that page's
  known bugs too. A layout bug the phone check finds is pinned the same way,
  with `atPhoneWidth`: its pattern matches the check's wording for that bug
  alone ("its button … is cut off on the right", "it scrolls sideways to …
  px: div… reaches"), and a try whose visit had no time left for the phone
  check doesn't count; with no try that ran it, the test notes "pin not
  evaluated at phone width" rather than pass as if the bug were fixed.
- **When the fix lands,** drop the bug from `KNOWN_BUGS` and its visit from
  `REPRODUCTIONS`, and keep a visit that showed it every time as a test of
  its own that must load cleanly: the pages that show an age (#17309,
  #17310) still open with the browser's clock ahead.
- **A bug that shows only now and then**, with no visit that shows it every
  time, can't be pinned: CI accepts a pinned test only if it fails every
  run. Add it to `INTERMITTENT_BUGS` (see **Intermittent bugs** above), with
  the pages it has been seen on. On those pages the guard notes its errors,
  and the crawl does the same for a problem its own checks find, with a
  `known bug seen` annotation rather than a failure. Each is matched against
  the page it happened on, never the path the visit opened: what the checks
  found, against the page they ran on, where the visit's tab ended up; what
  the guard collected, as the guard decided it, against the page each error
  came from. On any other
  page it still fails, until that page is added with the run that showed it
  there.

## What people type, and one-time links' secrets

`url-privacy-journey.spec.ts` keeps both out of URLs and out of analytics.

**Forms before a page is ready.** Until a page hydrates, a form in its server
HTML has no submit handler: a submit is the browser's own, a GET unless the
form says POST, which puts every named field in the URL, and from there in
history, request logs and what analytics record. The journey opens every page
in `src/app` (`route-table.ts`) with JavaScript off, signed out, signed in
and as an admin, as the route crawl picks them. Pages rendered in the browser
are opened at any id; the Marketplace's and the admin preview use real
samples. In each form it types a value of its own into every field a person
types in (`forms-before-hydration.ts`), then sends it the two ways it can be
sent before the page is ready:

- **as a person:** the first enabled submit button, or Enter in the form's
  only typed field. A disabled button stops both;
- **as a script:** the form's own `submit()`, as a password manager's
  auto-submit can call it. No disabled button stops it, so a form whose
  fields would go in a URL says `method="post"`.

No typed value may reach the page's URL or any URL the browser requested. A
form whose fields refuse the journey's values fails too: where a person's
would go is unknown. The report (`forms.json`, attached) lists every form,
who sent it and where it went.

**A reset link's token and analytics.** The journey points the browser's
PostHog at a host its context answers (`analytics-capture.ts`): a
`NEXT_PUBLIC_PW_TEST=true` build reads `autogpt-pw-analytics` from local
storage and runs PostHog against that host, with analytics allowed
(`services/analytics/pw-analytics.ts`). A signed-in user opens
`/reset-password?token=…`, types a new password, sends it, and follows a link
on. Every page view must carry the link masked (`token=[REDACTED]`), as its
URL and as the next page's referrer, and so must the person's initial URL in
their sign-in and their flag requests. No request to analytics may carry the
token or the password.

## Run locally

Start a full stack in the journeys configuration, then point Playwright at it.
Mirror CI's backend settings; `docker-compose.journeys.yml` adds the scripted
model AutoPilot chats with (see below):

```bash
cd autogpt_platform
make init-env
python ../.github/scripts/hosted_journeys_env.py >> backend/.env
NEXT_PUBLIC_PW_TEST=true docker compose -f docker-compose.yml \
  -f docker-compose.journeys.yml up -d --build
# The expert roster's workflows, then the roster again (see below):
docker compose -f docker-compose.yml -f docker-compose.journeys.yml run --rm \
  --no-deps rest_server python -m test.load_store_agents --local-media
docker compose -f docker-compose.yml -f docker-compose.journeys.yml up publish_skills
cd frontend
PLAYWRIGHT_JOURNEY_COST_PER_NODE=1 PLAYWRIGHT_JOURNEY_TIER=PRO \
  pnpm exec playwright test --config playwright.journeys.config.ts --project hosted
# one journey, headed:
pnpm exec playwright test --config playwright.journeys.config.ts --project hosted run-correctness --headed
```

Journeys that call the backend directly, such as a webhook delivery, use
`PLAYWRIGHT_BACKEND_URL` (default `http://localhost:8006`). Set it whenever
`PLAYWRIGHT_BASE_URL` points at a remote stack.

The external API (`/api/v2`, keys made in Settings) goes through
`ExternalAPI` in `external-api.ts`, with no cookies, so only the key lets a
call in. A test revokes every key it makes at teardown, and deletes the
schedules of its own workflows only, so an account it reuses
(`PLAYWRIGHT_JOURNEY_EMAIL`) keeps its own; its schedule checks look at its
own workflow's alone, for the same reason. On such an account it first
revokes the keys an earlier run left live, so a killed run's keys don't pile
up: only those named as the journey names its keys (`Journey <role>
<stamp>`, `journey-keys.ts`), so none a person made, and only those over an
hour old, so none of a test running beside it.

The API lets 5 unauthenticated calls a minute through per client address, a
revoked key's included:

- Against a backend on this machine, where every journey shares one address,
  each call names an address of its own in `X-Forwarded-For`, as sign-ups do
  (`authHeaders`). That works only while the stack leaves `TRUSTED_PROXIES`
  unset, as CI's does.
- Elsewhere (a deployed preview, or a stack with `TRUSTED_PROXIES` set),
  `UnauthenticatedPace` keeps within the limit by the API's
  `X-RateLimit-Remaining` and `X-RateLimit-Reset`. The revoked-key test's
  first call still goes at once; a later one can wait up to a minute for the
  window to roll over. Other unauthenticated calls from that address share the
  window, so run that test on one worker there.

The expert roster's workflows are the official marketplace listings
(`backend/agents`), and `publish_skills` installs the roster when the stack
starts, skipping any workflow whose listing isn't there yet. CI loads the
listings before the stack starts; the commands above load them into the
running stack instead, then publish the roster again. `--local-media` gives the
listings and their creator placeholder images in the stack's own media storage,
as CI does, so no page fetches the production images the CSV points at.

The frontend must be built with `NEXT_PUBLIC_PW_TEST=true`; only that build
reads the hosted flag values the fixtures hand it.
`PLAYWRIGHT_JOURNEY_COST_PER_NODE` tells cost assertions what the stack bills
per node execution: `1` with `EXECUTION_COST_COUNT_THRESHOLD=1`, otherwise
leave it unset for `0`.

The tier grant and the copilot cost check use `DATABASE_URL` from
`frontend/.env`; if your stack's Postgres isn't on `localhost:5432`, set
`PLAYWRIGHT_JOURNEY_DATABASE_URL`.

### Chatting with AutoPilot: the scripted model

Journeys that chat run the real copilot pipeline (engine, tool calls,
persistence, streaming and reconnects, cost accounting) against
`autogpt_platform/scripted_model`, a fake model provider that plays each
model turn from a script. `docker-compose.journeys.yml` starts it and points
AutoPilot at it, in place of `CHAT_TEST_MODE`'s canned reply.

- **Write the script** in `model-scripts/<name>.json`: the text, tool calls
  (with their exact arguments) and token usage of each model turn, in order.
  The format is in `scripted_model/README.md`.
- **Pick it** with `scriptedRun("<name>")` from `scripted-model.ts`, and put
  its `marker` in the chat message.
- **Import the script** in the spec to know what to expect, as
  `copilot-build-agent-journey.spec.ts` does.
- **Check the run** with the helpers in `scripted-model.ts`:
  `expectEachTurnOnce` (every turn asked for once, every expected tool result
  seen, every reply delivered in full) and `expectChargedWhatWasBilled` (the
  copilot's cost ledger charged exactly what the model billed). They read the
  scripted model's journal at `localhost:4010`.
- **A block run with the user's own key:** the stack points Anthropic clients
  at the scripted model too, so an AI block run with an Anthropic key the
  journey's user saved lands there. `readJournalForKey` lists the calls made
  with that key, as `copilot-connect-card-journey.spec.ts` does. Its connect
  card steps (ask, add a key on the card, check the save) are in
  `connect-card.ts`.
- **An expert's kickoff** is a message the platform writes, so no marker can
  be typed into it. Put the marker in the expert's writing sample at the
  hire's voice pick: the system prompt carries the sample, and the scripted
  model looks there when no user message has a marker
  (`experts-journey.spec.ts`).
- **An id a tool returned**, such as a schedule's, passed on to the next
  tool call: `$from_tool_result` in the call's input reads it from that
  result (`scripted_model/README.md`).

- **Chat helpers** are in `copilot-chat.ts`. `recordChatStreams` records the
  body of every chat stream as the browser received it (Chromium keeps no
  streamed body for Playwright), and `cutChatStreams` fails the open ones the
  way a dropped connection does. `context.setOffline` can't do that: Chromium
  lets a stream that is already open finish.

A request the script can't answer (no marker, past the last turn, a tool the
platform didn't offer) fails the turn with the reason, which shows in the
scripted model's container log and journal. These journeys skip against a
deployed app, whose AutoPilot uses real models.

### Paying: the fake Stripe

The hosted configuration points the backend's Stripe at the scripted model
too (its "Fake Stripe" section), so a journey pays the way a user does: the
app opens the fake's checkout page, **Pay** sends the platform a signed
`checkout.session.completed` webhook and then returns to `success_url`.
`billing-journey.spec.ts` buys credits this way.

Plans work the same way. The fake sells Pro and Max at its own prices
(`scripted_model/scripted_model/fake_stripe/catalog.json`), and the hosted
configuration builds the platform's price flag from that file.
**Subscribe** starts the subscription and pays its first invoice, the billing
portal's **Cancel plan** sets it to cancel at the period's end, and the
journey ends a period with `endSubscriptionPeriod`.
`subscription-journey.spec.ts` buys Pro, cancels or resumes it, and lets the
period end. The helpers are in `fake-stripe.ts`:

- `checkoutSessionID` reads the session from the checkout page's URL.
- `holdWebhooks` keeps the payment's webhook until `deliverEvent` sends it,
  for a webhook that arrives after the user is back.
- `stripeEvents` lists the events about a session with each delivery's HTTP
  status from the platform; `deliverEvent` sends one again, as Stripe
  retries, and `sendEvent` sends a new event type about it.
- `unservedStripeRequests` lists Stripe calls the fake doesn't model since a
  `stripeRequestCursor` the journey took when it started; a journey that buys
  something checks it's empty.
- `customerStripeEvents` lists every event about a customer's objects, to
  check the platform acknowledged each one; an event the platform's own API
  call raised arrives a moment after that call's answer.
- `stripeObject` reads an object as the fake holds it (a subscription's
  period, an invoice's number), and `endSubscriptionPeriod` ends a
  subscription's period now: it renews, or ends if it was set to cancel.

They skip against a deployed app, whose Stripe is real (test mode on
previews).

### Reading email: the fake Postmark

`docker-compose.journeys.yml` points the backend's Postmark client at the
scripted model too (its "Fake Postmark" section, `POSTMARK_API_URL`), so every
email the stack sends stays in it: notifications, and Better Auth's reset and
verification emails, which the frontend hands to the backend's mailer. A
journey reads what was sent with `fake-postmark.ts`:

```ts
const user = await provisionNewJourneyUser(page, {
  emailDomain: CAPTURED_EMAIL_DOMAIN,
});
// … the step that sends it …
const [email] = await waitForEmails(user.email, 1, {
  matching: (sent) => sent.subject === "Reset your AutoGPT Platform password",
});
await page.goto(emailLink(email, /\/api\/auth\/reset-password\//));
```

- **Sign the user up at `CAPTURED_EMAIL_DOMAIN`.** The backend never mails
  `@previews.agpt.co`, the journey users' domain against a deployed app, and
  `PLAYWRIGHT_JOURNEY_EMAIL_DOMAIN` can name any other.
- `waitForEmails(address, count, { matching, timeout })` waits for `count`
  emails to the address, counting only those `matching` picks out, and
  returns them oldest first. It fails when the deadline passes first, and
  when more than `count` have arrived. A copy can still arrive after it
  returns, so read `capturedEmails(address)` again once the journey's steps
  are done, to check the email went once.
- The default deadline (15 s) suits auth email, which is sent while the
  request that asked for it is answered. A notification email waits in
  RabbitMQ for the notification service, so give it
  `timeout: QUEUED_EMAIL_TIMEOUT_MS`.
- Each email has `to`, `cc`, `bcc`, `subject`, `tag` (the notification type,
  `auth` or `owner_email`), `text_body`, `html_body` and `headers`.
- `emailLink(email, pattern)` returns the one link `pattern` matches. It must
  be in the plain-text part, and the HTML part must link there and nowhere
  else matching.
- `forgetCapturedEmails(address)` empties the address's inbox.
- **Product email** (Marketplace reviews, Alerts, Briefings) goes only to an
  address its owner has verified, on a plan: journey users have one; verify
  the address the way `verifyAddress` in `email-journey.spec.ts` does.
- An absence ("no email once it's switched off") needs a sign that the
  sender has worked past it, and none is exact: a skipped notification
  leaves no trace, and the notification queue runs ten handlers at once, so
  a later email doesn't strictly follow it. `email-journey.spec.ts` waits
  for another user's email, sent after a few more steps, and says so in a
  comment. Such a check can miss a regression in a rare run; it never fails
  a working one.

They skip against a deployed app, whose email is real.
`email-journey.spec.ts` checks a password reset and a Marketplace review's
email this way.

### Reading analytics: the fake PostHog and a stand-in Cookiebot

`docker-compose.journeys.yml` points the backend's PostHog client at the
scripted model too (its "Fake PostHog" section, `POSTHOG_HOST`), so every
event the backend sends stays in it. `fake-posthog.ts` reads it:

- `receivedEvents(userID)` lists the person's events in the order PostHog
  received them; `propertySet(events, property)` is what their `$set`s gave a
  person property, in order, and `waitForEvents(userID, event)` waits for one.
- `untilReceived(page, userID)` waits until everything the backend sent for
  the person so far has arrived: it asks for the account again
  (`POST /api/auth/user`), which sends the person's tier after anything queued
  before it. An absence ("nothing was recorded") is checked after it, so it
  isn't an event still on its way.
- `expectLastMarketingConsent(page, userID, expected)` is the
  `marketing_consent` check below.

The browser's PostHog is `analytics-capture.ts`. `captureAnalytics(context)`
forces analytics on, as for a visitor who allowed it; with
`{ consent: "cookiebot" }` the browser follows the visitor's Cookiebot answer
instead, so a journey reads what is sent for each answer. Each captured event
has the `timestamp` the browser captured it at.

Cookiebot is a third party (`consent.cookiebot.com/uc.js`), so a journey
stands it in with `cookiebot-stub.ts`. `installCookiebot(context, baseURL)` turns
the consent manager on for that context alone (a Playwright build reads a
domain group id from the `autogpt-pw-cookiebot` cookie,
`services/consent/pw-cookiebot.ts`; other builds never do) and answers uc.js
with a stand-in that keeps its contract: the `CookieConsent` cookie, `-1` for a
visitor outside every region (`outsideRegions: true`), `window.Cookiebot`
with `hasResponse` and `renew()`, its events, and asking again over an answer
stored under an older banner version (`askAgain()`, from the next page load).
`answerBanner(page, answer)` answers its banner as a person would,
`expectAnsweredOutsideRegions(page)` waits for the `-1` a visitor outside every
region gets with no banner, and `openCookieSettings(page)` reopens it from
Settings, Account.

`marketing-consent-journey.spec.ts` sweeps every consent state over every way
in (sign-up with the form, through the email link and from an OAuth sign-up's
landing, sign-in, and every change of answer while signed in), and checks that
the last `marketing_consent` PostHog received is the answer's, that
`signup_completed` carries it, and that the browser sent PostHog nothing
unless statistics was allowed. They skip against a deployed app.

### Calling an MCP server: the fake MCP server

The scripted model is also an MCP server (its "Fake MCP server" section) that
speaks both eras of the protocol the platform's client does, with a few
tools that answer, fail with a tool error, answer 503 or hang up. The stack
trusts its host the way an operator trusts a server on their own network
(`TRUST_ENDPOINTS_FOR_REQUESTS`), so a workflow or AutoPilot reaches it.
`mcp-client.ts` has the helpers:

- `fakeMCPServer(era, { secure, catalog })` gives a server no other test
  uses: its URL, plain http for a workflow, https for AutoPilot, which
  reaches an MCP server only over https. A person types that URL; give the
  chat's script a `$from_user_text` read for it. With `catalog` it lists 275
  tools, as many and as large as Higgsfield's, `list_projects` among them.
- `sentToServer(server)` lists what the platform sent it, a request an entry
  (`server/discover`, `tools/call add`); `oneConnection(era, ...requests)` is
  what one connection of the client sends that era's server around them.
  `fakeMCPCalls(server)` has each request's arguments, session, TLS, how
  the fake answered and the size of its answer.
- `addMCPTool(page, server, tool)` adds the MCP Tool block in the builder
  through its connect dialog; `runInBuilder` runs the saved workflow and reads
  its steps back; `expectNodeShows` checks a node's status and output.

`mcp-client-journey.spec.ts` runs a tool from a workflow on each era, a tool
error and a server going down mid-run, asks AutoPilot to run one, which
waits for the person's approval first, and has AutoPilot search a 275-tool
server for a tool past the first 100 and run it. They skip against a
deployed app.

### Tasks

Tasks and the new Home are behind the `expert-tasks` flag, which is off for
every account on the journeys stack: its fake PostHog serves no flags unless
a journey sets them. A journey turns tasks on for its own account in two
places. Every other journey sets neither, so it keeps today's product.

- **The backend: the fake PostHog.** The fake answers the backend's flag
  reads with the flags a journey set for that account, through
  `PUT /__posthog__/flags?distinct_id=<user id>` with `{flag_key: value}`
  (`setAccountFlags` in `fake-posthog.ts`; the scripted model README's "Fake
  PostHog" section). The backend reads them as it reads PostHog, so
  `expert-tasks: true` turns tasks on for the account through the flag (tasks
  group `flag`). Set them right after sign-up, before onboarding or any page
  asks whether tasks are on: each backend process keeps the tasks switch's
  answer for a minute, a "no" included. The `accountFlags` option sets them
  at that point (`turnOnForAccount` in `expert-tasks.ts`):
  `test.use({ accountFlags: ["expert-tasks"] })` for `journeyUser`, or
  `provisionNewJourneyUser(page, { accountFlags })` and
  `signUpForOnboarding(page, { accountFlags })` for a user the journey makes
  itself.
- **The page: `flagOverrides`.** A Playwright build serves the hosted flag
  values with the journey's overrides and never what `/api/feature-flags`
  answers, so the journey also sets
  `test.use({ flagOverrides: { "expert-tasks": true } })`. Its first step
  checks the two agree: `GET /api/proxy/api/feature-flags` answers
  `flags["expert-tasks"] === true` for the account.
- **Approval cards** park only while `copilot-auto-mode` is on. PostHog
  serves it as a variant, and the code reads `true` or `"enforce"` as on and
  `"shadow"` as off (it judges every call and holds none). It is off on this
  stack unless a journey sets it. The same switch turns it on for one
  account: `accountFlags: ["expert-tasks", "copilot-auto-mode"]` serves it as
  `true` (`setAccountFlags` takes `"enforce"` too), and add
  `"copilot-auto-mode": true` to `flagOverrides` so the page shows the
  chat's approval mode too. Create the chat with `autopilot_mode: "ask_first"`
  (`POST /api/proxy/api/chat/sessions`), where platform tools always ask, so
  every run parks the same cards.
- **The keeper runs on saved facts alone.** The stack turns off its Jev checks
  and its small model (`CHAT_TASK_KEEPER_JEV_ENABLED=false`,
  `CHAT_TASK_KEEPER_LLM_ENABLED=false`), so a journey proves what the saved
  facts decide, and the keeper sends the scripted model nothing.
- **To-do lists:** the platform runs the command-line agent with
  `CLAUDE_CODE_ENABLE_TASKS=0` (`backend/copilot/sdk/env.py`), so it offers
  `TodoWrite`. Without it, a script's `TodoWrite` fails with "did not offer".
- **Otto's task email** goes out within seconds: the stack looks every 5 s
  (`TASK_EMAIL_CHECK_INTERVAL_SECS`) and waits for no quiet period, no
  settling and no pause in the person's activity (`TASK_EMAIL_QUIET_SECS`,
  `TASK_EMAIL_MAX_WAIT_SECS` and `TASK_EMAIL_ACTIVE_SECS` are 0). The account
  still needs tasks on through its arm, a verified address, a plan and Alerts
  on (the default). Wait with
  `waitForEmails(user.email, 1, { matching: (e) => e.tag === "task_update", timeout: QUEUED_EMAIL_TIMEOUT_MS })`,
  and read `capturedEmails` again once the journey's steps are done: one email
  for a task's state, never two.
- **A compaction mid-task:** a turn whose `usage` reports
  `cache_read_input_tokens` over the stack's trigger (150,000 is enough) makes
  the command-line agent compact before its next request, once the chat has
  earlier exchanges (three are enough). The scripted model answers that
  request with a summary that carries the run's marker (`compaction_summary`,
  `scripted_model/README.md`), and the request after it gets the script's next
  turn. The journal has it as `kind: "compaction"`; `expectEachTurnOnce`
  counts turns only.
- **Flag off:** a journey with no arm and no override checks the tasks
  prompt and tools are absent, with `expect_system_text_absent` and
  `expect_tools_not_offered` (`offer_next_step`, `list_team_tasks` and, in a
  chat with Otto, `handoff_to_expert`). The `<expert_task>` block
  (`expect_user_text_absent`) is only worth checking on a message that would
  carry one with tasks on: one sent after a to-do list in the same chat. A
  message typed into a new chat carries none, on or off: no task is open in
  the chat yet.
- **Where things are:** the journeys are in `expert-tasks-journey.spec.ts`
  (flag on) and `expert-tasks-flag-off-journey.spec.ts`. They read the tasks
  API and the database with `expert-tasks.ts`, the chat's cards with
  `task-card.ts`, Home's tasks with `home-tasks.ts`, and walk the onboarding
  wizard and seed a suggested first task with `onboarding-suggestions.ts`.

### Projects: `hosted` and `selfhost`

`selfhost-journey.spec.ts` asserts that nothing hosted-only exists (no
billing, paywall or third-party hosts), so it fails by design on the hosted
configuration. The config runs it only in the `selfhost` project, against a
self-hosted build (see the spec's header); every other journey is in
`hosted`. CI's journeys legs run `--project hosted`.

**TODO:** a `journeys-selfhost` CI leg (compose stack with hosted flags off,
no `CHAT_TEST_MODE`, since the spec expects "No AI connection") would run it
on every PR. It's not added yet: it's a third runner per run, and its config
needs settling first.

## Run against a preview (`!deploy`)

```bash
PLAYWRIGHT_BASE_URL=https://autogpt-pr-<N>.vercel.app \
  pnpm exec playwright test --config playwright.journeys.config.ts --project hosted
```

- The route crawl's pinned phone-layout bugs attach a 390 px screenshot on
  every run, admin pages' included. Against a deployed stack, `test-results`
  and the HTML report keep what those pages showed, so keep them to the team.
- Journeys present a normal Chrome user agent (`user-agent.ts`; override with
  `PLAYWRIGHT_USER_AGENT`). PostHog's edge returns no flags at all to a
  `HeadlessChrome` user agent, so with the default headless one, dev and
  previews would serve every flag off: no paywall, no experts, old layout.
  A context you create with `browser.newContext()` doesn't inherit the
  config, so pass it `userAgent: JOURNEY_USER_AGENT` yourself, and call
  `markChangelogSeen(context)` so its pages get the changelog from the
  fixture instead of agpt.co (`asAnotherPerson` does both).
- Users sign up as `journey-<id>@previews.agpt.co`, which the preview
  allowlist accepts. Override the domain with `PLAYWRIGHT_JOURNEY_EMAIL_DOMAIN`.
- Previews run with `ENABLE_PLATFORM_PAYMENT` on, so a fresh user is
  paywalled: running an agent gets a 402. For journeys
  that run agents, sign in as a paid account instead with
  `PLAYWRIGHT_JOURNEY_EMAIL` and `PLAYWRIGHT_JOURNEY_PASSWORD`. Never put a
  real password in a log, commit or PR.
- Sign-ups are capped at 5 per client IP per 10 minutes, so a full run from
  one machine can hit `429`. Reuse an account as above, or run fewer
  journeys at once.
- Setting `PLAYWRIGHT_JOURNEY_DATABASE_URL` for a deployed stack also lets the
  marketplace journey make a temporary admin there and approve its test
  listings, which stay on that stack. The role is taken back at teardown, but
  tokens already issued keep it until they expire, within an hour
  (`admin-role.ts`). Without the variable, that journey skips.

## In CI

Journeys run as three Playwright shards, jobs `end-to-end tests (journeys 1/3)`
to `end-to-end tests (journeys 3/3)` in
`.github/workflows/platform-fullstack-ci.yml`. Each is a matrix leg beside the
smoke suite with its own runner and stack, so they add no wall clock. They're
**advisory** for now (`ADVISORY_CHECK_RUN_PREFIXES` in
`.github/workflows/scripts/check_actions_status.py`): a failure shows on the
PR but doesn't block merging. They become blocking once they have proven
stable.

- **Shards:** the three legs are identical except `shard_index`; Playwright
  gets `--shard=<shard_index>/<shard_total>`. The journeys config inherits
  `fullyParallel: true` from `playwright.config.ts`, so Playwright cuts the
  listed tests, not files, in file order, into slices of equal count: shard 1
  runs the first third of the list. The slices hold equal counts, not equal
  times: the long journeys aren't spread evenly through the list.
- **The floor:** `min_tests` on the journeys legs is the pinned inventory of
  the whole suite, the same number on every leg, not a per-shard count. Raise
  it when you add journeys (`.github/scripts/test_e2e_seed_cache_contract.py`
  pins it too). Count them with
  `pnpm exec playwright test --config playwright.journeys.config.ts --project hosted --list`;
  the last line reads `Total: N tests in M files`, and listing needs no
  stack. Each leg runs that listing while its stack builds, in "Count the
  shard's tests", and fails if the total is below `min_tests`. It then lists
  its own shard, with the run's `--shard` and `--repeat-each`, and
  `validate_playwright_json.py` gets that count as `--min-tests`, so a shard
  that runs fewer tests than it listed fails too.
- **Reports and traces:** each shard uploads its own pair of artifacts,
  `playwright-report-journeys-<shard_index>` and
  `playwright-test-results-journeys-<shard_index>`. A test's trace and
  `results.json` entry are in the artifact of the shard that ran it; download
  them all with
  `gh run download <run> -p 'playwright-test-results-journeys-*'`.
- Check a new journey for flakiness before relying on it: dispatch the
  workflow on your branch with `journeys_repeat_each`, e.g.
  `gh workflow run platform-fullstack-ci.yml --ref <branch> -f journeys_repeat_each=10`.
  The repeated list is split the same way, so each journey still runs 10
  times across the shards.
- **When to add a shard:** no journeys leg should be the run's slowest job.
  When the slowest one keeps finishing after the smoke leg, add a shard rather
  than lengthening it: copy a journeys leg with the next `shard_index`, and set
  `shard_total` on every leg to the new count. Every leg's name changes
  (`journeys 1/3` becomes `journeys 1/4`); the status check treats any
  `end-to-end tests (journeys …` check as advisory, so it needs no edit. Then
  update `.github/scripts/test_e2e_seed_cache_contract.py`, which pins the
  shard legs and their arguments (`test_journeys_run_as_identical_shards`)
  and their job and artifact names
  (`test_each_leg_has_its_own_job_and_artifact_names`). Each shard costs a
  runner that builds its own stack, 10 to 15 minutes before the first test,
  so a shard shortens a leg's Playwright step but never its setup.

## Hosted vs self-hosted configuration

The journeys legs run as close to the hosted product as one compose stack
allows. Flag values live in `hosted-flags.json`, read by both sides:

- **Backend:** `.github/scripts/hosted_journeys_env.py` turns them into
  `FORCE_FLAG_<NAME>` lines in `backend/.env`, plus `ENABLE_CREDIT=true`
  and `ENABLE_PLATFORM_PAYMENT=true`. It also sets the one JSON flag the
  stack needs, which only the backend reads: `copilot-tier-stripe-prices`,
  built from the fake Stripe's catalogue. `FORCE_FLAG_<NAME>` holding a JSON
  object or array sets a JSON-valued flag (`_NON_BOOLEAN_FLAG_VALUES` in
  `backend/util/feature_flag/__init__.py`), and the backend logs a warning
  naming the variable the first time it reads one.
  `NEXT_PUBLIC_FORCE_FLAG_<NAME>` never sets a JSON-valued flag.
- **Frontend:** the fixtures write them to local storage before the app
  loads, and a `NEXT_PUBLIC_PW_TEST=true` build serves them
  (`services/feature-flags/pw-flag-overrides.ts`). That lets both legs share
  one cached frontend image; build-time `NEXT_PUBLIC_FORCE_FLAG_*` would mean
  a second, uncached Next.js build on every run.

Organizations stay off for every journey user, as in production, and
`hosted-flags.json` leaves `SHOW_ORG_SETTINGS` out on purpose: any
`FORCE_FLAG_SHOW_ORG_SETTINGS`, `false` included, decides for every account
and switches off the admin grants. The organizations journey turns them on
for its own people with a grant through the admin API, as an admin does for a
customer, plus a `SHOW_ORG_SETTINGS` flag override for their browsers
(`organizations.ts`). The same admin then sets an active plan for each team
organization the journey makes (`setTeamPlan`), as for a customer who bought
one: without it, saving a workflow there is refused (402) and nobody can be
invited. Without `PLAYWRIGHT_JOURNEY_DATABASE_URL` it can't make the admin,
so those tests skip; the test that checks organizations stay off still runs,
unless the backend already has them on for the account (an existing
`PLAYWRIGHT_JOURNEY_EMAIL` account's grant), when it skips too.

Differences from hosted that are still open:

| Area               | Journeys leg                                                                                                                                                                                                                                               | Hosted                                                                         |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Payments           | `ENABLE_PLATFORM_PAYMENT` **on**; most journey users get a paid tier without Stripe. Plans and credit top-ups go through the fake Stripe's checkout, billing portal and webhooks; trials and paid plan changes (Pro to Max) stay untested                  | On, with Stripe: NO_TIER users get a 402 until they subscribe or start a trial |
| Node execution fee | 1 credit per node (`EXECUTION_COST_COUNT_THRESHOLD=1`), so a run's cost is visible                                                                                                                                                                         | 1 credit per 100 node executions                                               |
| Copilot            | The scripted model: the real engine (Claude Agent SDK), tools, persistence, streaming and cost, with scripted model turns. Memory (Graphiti) calls fail, so turns run without memory                                                                       | Real models                                                                    |
| Flag source        | Fixed values from `hosted-flags.json`; plan prices from the fake Stripe's catalogue; other JSON flags (model routing, tier limits) at code defaults                                                                                                        | PostHog with targeting                                                         |
| `BEHAVE_AS`        | `LOCAL` on both sides; the frontend's is build time                                                                                                                                                                                                        | `CLOUD`                                                                        |
| Pods               | One `executor`, one `copilot_executor`                                                                                                                                                                                                                     | Many                                                                           |
| Frontend runtime   | Next.js standalone server in Docker                                                                                                                                                                                                                        | Vercel (body size limits, edge routing)                                        |
| External services  | No OAuth providers or E2B; Stripe, Postmark, PostHog (the backend's) and an MCP server are fakes in the scripted model, whose host is the one internal host trusted; Cookiebot is a stand-in in the browser; ClamAV, Redis, RabbitMQ and FalkorDB are real | Real                                                                           |
| LLM keys           | None; blocks that need platform credentials fail. Anthropic clients point at the scripted model, so a block run with the user's own Anthropic key reaches it                                                                                               | Platform keys                                                                  |
| Origin             | `http://localhost:3000`                                                                                                                                                                                                                                    | HTTPS                                                                          |
