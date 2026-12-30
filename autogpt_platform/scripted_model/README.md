# Scripted model

A fake model provider for tests. A Playwright journey drives the real copilot
pipeline (engine, tool routing and execution, persistence, streaming and
resume, cost accounting) while this server plays the model, turn by turn, from
a script. `CHAT_TEST_MODE`'s canned reply skips all of that.

It is also the journeys stack's Stripe, Postmark, PostHog and MCP server: see
[Fake Stripe](#fake-stripe), [Fake Postmark](#fake-postmark),
[Fake PostHog](#fake-posthog) and [Fake MCP server](#fake-mcp-server).

It only runs where `docker-compose.journeys.yml` is added: CI's journeys leg
and local test stacks. Self-hosted and hosted deployments never start it.

## How the platform reaches it

`docker-compose.journeys.yml` points the chat, memory LLM and memory embedder
base URLs at `http://scripted_model:4010/api/v1`, so both engines and their
side calls come here:

| Caller | Request | Dialect |
| --- | --- | --- |
| SDK engine (the Claude Agent SDK's CLI, the default) | `POST /api/v1/messages` | Anthropic Messages, streamed |
| Baseline engine (`CHAT_USE_CLAUDE_AGENT_SDK=false`) | `POST /api/v1/chat/completions` | OpenAI chat completions, streamed |
| Side calls (session title) | `POST /api/v1/chat/completions` | non-streamed, no tools |
| Memory extraction | `POST /api/v1/responses` | OpenAI Responses, structured output |
| Memory search | `POST /api/v1/embeddings` | OpenAI Embeddings |

The CLI also sends `HEAD /api/api/hello` to check it can reach the server,
and may ask `POST /api/v1/messages/count_tokens`; both are answered.

## Scripts

A journey picks a script with a marker in its chat message:
`[[script:<name>]]`, or `[[script:<name>#<nonce>]]` to find its own requests
in the journal. Scripts are JSON files in
`frontend/src/playwright/journeys/model-scripts/`, mounted at `/scripts` and
read on every request (edits apply without a restart). A journey imports its
script to know what to expect.

```json
{
  "description": "What the journey checks.",
  "title": "Answer to side calls, e.g. the chat's title",
  "compaction_summary": "Optional: what a compaction's summary says",
  "turns": [
    {
      "text": "Let me check your library first.",
      "tool_calls": [{ "name": "find_library_agent", "input": { "query": "doubler" } }],
      "usage": { "input_tokens": 3000, "output_tokens": 40,
                 "cache_read_input_tokens": 20000, "cache_creation_input_tokens": 0 },
      "stream": { "chunk_words": 3, "delay_ms": 15 }
    },
    {
      "expect_tool_results": [{ "tool": "find_library_agent", "contains": "No agents" }],
      "text": "You don't have one yet. Want me to build it?",
      "usage": { "input_tokens": 3400, "output_tokens": 20 }
    },
    {
      "expect_user_text": "Yes, build it",
      "text": "On it.",
      "usage": { "input_tokens": 3500, "output_tokens": 5 }
    }
  ]
}
```

- **A turn the platform sends itself**, such as an expert's kickoff, has no
  message the journey can type a marker into. When no user message holds
  one, the marker is looked for in the system prompt, so a journey puts it in
  text the user sets that the system prompt carries: an expert's writing
  sample (`<voice_preferences>`). A marker in a user message still wins.
  The sample stays in that expert's system prompt, so every later request
  of that hire with no marker of its own goes to the same script, a turn the
  platform starts later included. Give such a turn its own marker in a user
  message, or expect it to run past the script's end.
- **Which turn answers a request:** turn `n` answers the request whose
  conversation already holds `n` assistant messages after the user message
  that carries the marker. Requests carry the whole conversation, so the
  server keeps no state: concurrent runs of one script, a retried turn and a
  resumed session all land on the right turn. A follow-up the user queued
  during a turn reaches the model after that turn's answer, so it gets the
  next turn.
- **A message with a marker of its own** starts that script: when several
  user messages carry one, the newest picks the script. After a stopped
  turn, the platform may resume the conversation or hand it to the model as
  text inside the next message, so a journey that sends a message after a
  Stop gives it its own marker; either way it gets that script's first turn
  (`copilot-stop-journey.spec.ts`).
- **The newest marker is read from the user's own words.** The platform
  adds tagged blocks to a user message, such as recalled memories
  (`<memory_context>`) or the earlier chat passed on as text
  (`<conversation_history>`). These can quote earlier messages of the chat,
  or of the user's other chats, markers and all, so a marker inside a tagged
  block never outranks one the user typed. A request with no marker in the
  user's own words, such as a title request that quotes the chat inside a
  `<conversation>` tag, takes the first marker in its user messages.
- **Tools:** name them as the baseline engine does (`find_library_agent`).
  The SDK engine offers them as `mcp__copilot__find_library_agent`; the server
  calls whichever the request offers. Most platform tools (`create_agent`,
  `edit_agent` and others) are deferred: on both engines the model reaches
  them through `run_capability` with `{"id": "tool:<name>", "input": {...}}`,
  and `create_agent` needs the building guide read first
  (`{"id": "skill:agent_building_guide"}`). See
  `model-scripts/build-doubler-agent.json`.
- **An argument read from a tool's result:** a model passes on an id it read
  from what a tool returned (`list_schedules`, then `pause_schedule`). In a
  tool call's input, write
  `{"$from_tool_result": {"tool": "run_capability", "pattern": "\"schedule_id\": \"([^\"]+)\""}}`
  in place of the value: it becomes the pattern's first group in that
  tool's results the request sends back, which are only the last turn's:
  of several calls to the tool in that turn, the last one with a match
  whose first group took part (an optional group can match empty-handed).
  An earlier turn's result is never read, unless the capture says
  `"any_turn": true`: then every turn's results are, newest first, as when a
  model acts on a review's id once the user has approved it in a later
  message (`model-scripts/mcp-add-approved.json`). No match fails the turn,
  naming the results it saw.
- **An argument read from what the user said:** a model passes on a URL the
  user gave it. `{"$from_user_text": {"pattern": "(https://\\S+)"}}` in place
  of the value becomes the first group of the pattern's last match in the
  user's own words, leaving out the blocks the platform adds (as the marker
  is). No match fails the turn.
- **Checks** are logged, and a journey asserts on them through the journal:
  - `expect_tool_results` against the tool results the platform sends back;
  - `expect_user_text` and `expect_user_text_absent`: text that must be, or
    must not be, in what the user said since the last answer, tagged blocks
    the platform adds included (`"<expert_task>"`);
  - `expect_tools_offered` and `expect_tools_not_offered`: lists of tools,
    named as in `tool_calls`, the request must offer or must not offer
    (`["offer_next_step"]`);
  - `expect_system_text` and `expect_system_text_absent`: text that must be,
    or must not be, in the system prompt (`"### Tasks"`).

  A failed check says what the request held instead: the tools it offered,
  or the text around what should not be there. A turn of a flag-on journey
  checks the flag's tools and prompt are there; a flag-off journey checks
  they are not.
- **Compaction:** once a reply reports more context than the command-line
  agent allows (`usage.cache_read_input_tokens`; the stack compacts at half of
  200,000 tokens), the agent compacts before its next request. That request
  offers the turn's tools and appends "Your task is to create a detailed
  summary of the conversation so far" to the last user message. It gets
  `<analysis>Compacted for the journey.</analysis>` and a `<summary>` holding
  the script's `compaction_summary` (or a default) and then the run's marker,
  not a turn. The agent keeps the summary's words in place of the
  conversation, so the request after it still finds the script, and the next
  turn answers it. The journal has it as `kind: "compaction"`, with its usage
  and cost and no turn number. The agent needs earlier exchanges in the chat
  to compact: with one it gives up (`too_few_groups`) and carries on, three
  are enough.
- **Streaming:** text goes out `chunk_words` words at a time, `delay_ms`
  apart.
- **Holding a reply open:** with `"hold_after_words": n` in `stream`, the
  reply stops after `n` words until the journey releases its run with
  `POST /__scripted__/release?nonce=<nonce>` (`releaseHeldReply` in
  `scripted-model.ts`), for example once it has cut the connection. The script
  needs a marker with a nonce. Each release lets one held reply through: one
  sent early lets the reply straight through, and a second held reply in the
  same run waits for a second release. A reply nobody releases finishes after
  two minutes and fails its journal check.

A request the script can't answer fails the turn with a 400 that says why:
no marker, an unknown script, a turn past the script's end (an extra tool
round or retry), a tool the platform didn't offer, or a compaction with no
marker to carry. A journey fails loudly
instead of waiting on a reply that never comes. A request that offers no tools
is a side call and gets the script's `title`.

Memory extraction requests get a minimal value for the object, array and scalar
schema forms Graphiti requests. Lists are empty and scalar fields use neutral
values, so the memory ingestion pipeline runs successfully without making up
facts about the test conversation. These calls are journaled as
`openai-responses` side calls. Memory searches get deterministic, nonzero
1536-dimensional vectors like `text-embedding-3-small`; Graphiti consumes its
configured 1024 dimensions. They are journaled as `openai-embeddings`.

## Cost

The server keeps the provider's invoice, priced in `invoice.py` from
Anthropic's list prices (the same as `backend/copilot/anthropic_rates.json`):

- chat completions report it as `usage.cost`, as OpenRouter does, which is
  what the baseline engine charges;
- the SDK engine charges the CLI's own estimate, priced from the same list.
  Message ids are `msg_…`, not OpenRouter's `gen-…`, so the platform doesn't
  try to look the cost up on openrouter.ai.

Each scripted chat-reply entry records `usage` and `cost_usd`, so a journey can
check that the platform recorded exactly what the provider billed.

## Journal

`GET http://localhost:4010/__scripted__/journal?nonce=<nonce>` (or
`?script=<name>`) lists a scripted run's chat requests: dialect, model, which
turn answered it, tool results (the first 2,000 characters of each, and its
whole length as `chars`), expectation checks, usage, cost, and whether
the whole reply reached the platform (`completed`). Each entry's `kind` is
`turn`, `side_call`, `compaction`, `error` or `unexpected`. Refused scripted
turns are there with their reason. Unfiltered reads also include memory side calls and
unexpected requests; memory calls deliberately have no script or nonce, usage,
or billed cost. The container log has one line per request.

Each entry also names the API key the request presented (`x-api-key`, or a
bearer token) as `credential`: the first 16 hex digits of its SHA-256, never
the key itself. `?credential=<fingerprint>` lists the requests made with one
key. The journeys stack points Anthropic clients at this server
(`ANTHROPIC_BASE_URL`), so an AI block run with a key the journey's user saved
lands here too, and a journey can check the block ran once, with that key.

## Fake Stripe

The hosted configuration (`.github/scripts/hosted_journeys_env.py`) points
the backend's Stripe SDK here (`STRIPE_API_BASE=http://scripted_model:4010/stripe`,
a `sk_test_` key and a webhook secret), so a journey buys credits and plans
through checkout and webhooks without a Stripe account. Objects live in
memory for the stack's lifetime, so ids stay the same across create, retrieve
and list: the backend reads Stripe back often. Objects take the shapes of the
API version the platform's SDK pins (`2026-11-18.endive`): a subscription's
period is on its items, an invoice's subscription under its `parent`, and an
invoice lists its payments only when asked to expand them.

**Plans.** The fake starts with the products and prices in
`scripted_model/fake_stripe/catalog.json` for sale, under fixed ids (Pro and
Max, monthly and yearly). A price's `lookup_key` is the key the platform's
`copilot-tier-stripe-prices` flag gives it (`PRO`, `PRO_YEARLY`), and the
journeys stack builds that flag from the same file, so the platform asks for
prices the fake has. Its amounts differ from the frontend's marketing prices
on purpose: a price on a page is the one Stripe charges.

| Platform call | What the fake does |
| --- | --- |
| `Customer.create` (its idempotency key too), `retrieve`, `modify`, `list` | keeps customers |
| `checkout.Session.create`, `retrieve` (with `expand`), `list`, `expire` | keeps sessions; a session's `url` is the fake's checkout page |
| `PaymentIntent.retrieve`, `PaymentMethod.list` | the payment a checkout or a plan's invoice took, and the card it saved |
| `Price.retrieve` | the catalogue's prices |
| `Subscription.list`/`retrieve` | the subscriptions checkouts started; a list leaves out cancelled ones unless `status` asks |
| `Subscription.modify` with `cancel_at_period_end`, `metadata`, `cancellation_details` | changes it, then sends `customer.subscription.updated` with `previous_attributes` |
| `Subscription.cancel` (`cancellation_details`, no final invoice) | ends it now, then sends `customer.subscription.deleted` |
| `Invoice.list`/`retrieve` | the paid invoices of subscriptions, each with a hosted page and the next number in its customer's sequence (`<prefix>-0001`, `-0002`) |
| `billing_portal.Session.create` | the fake's billing portal for the customer |

Anything else gets Stripe's 404 for an unknown URL and is listed at
`GET /__stripe__/requests?unserved=true&after=<n>`. So is a call to a URL the
fake serves with parameters it doesn't model, refused with a 400 that says
so: a subscription's price change (`items`) or trial end, a final invoice on
cancelling, an inline price or a one-time price on a subscription checkout,
a subscription checkout without a customer, with `subscription_data`
beyond its metadata and billing mode (a trial), or in flexible billing mode,
which is what Stripe takes one without a billing mode for. Subscription schedules (paid
downgrades) aren't modelled at all. That list is never trimmed. A journey
reads `GET /__stripe__/requests/cursor` when it starts and checks that nothing
after that is unserved. A request needs a test key (`sk_test_…`); a live key
is refused. As Stripe does, the fake refuses an inline price (`price_data`)
without a product (`product` or `product_data`) or an amount (`unit_amount`
or `unit_amount_decimal`), a recurring price in payment mode, and a
subscription checkout whose prices recur on different intervals (that takes
flexible billing). It also refuses what this API version dropped: a checkout's
`payment_method_types` and the `ui_mode` value `hosted`. It keeps no result under an
idempotency key for a request it refused. It totals a line as
Stripe does: the unit price times the quantity, rounded up to a whole minor
unit.

**Checkout.** A session's `url` is
`$FAKE_STRIPE_PUBLIC_URL/stripe/checkout/<id>` (the host port, for the
browser). Paying completes the session the way a card that needs no extra
step does:

- **Pay** (payment mode): a payment intent, the card saved to the customer
  when the session asked to keep it, the session `complete` and `paid`; then
  `checkout.session.completed`.
- **Subscribe** (subscription mode): the card saved to the customer, an
  active subscription with one period (a calendar month or year) and its
  first invoice (`subscription_create`), paid with the card; the session
  `complete` and `paid`, with its `subscription` and `invoice`. Then
  `customer.subscription.created`, `invoice.paid`,
  `invoice.payment_succeeded` and `checkout.session.completed`.

When both `FAKE_STRIPE_WEBHOOK_URL` and `FAKE_STRIPE_WEBHOOK_SECRET` are set,
the fake POSTs each event to that URL, signed with that secret as Stripe
signs (`Stripe-Signature: t=<ts>,v1=<HMAC-SHA256 of "<ts>.<payload>">`), and
only then redirects to `success_url`. So unless a journey held them, the
platform has the webhooks by the time the user is back. If either is unset,
nothing is sent: each delivery is recorded as failed ("no webhook endpoint").
**Cancel** links to `cancel_url`.

**Webhook order.** Events go out one at a time, in the order they happened;
one the platform never answers (refused, timed out, cut short) is recorded as
a failed delivery and the next goes out. One thread sends them, and only one:
`FakeStripe.close()`, which the tests call, stops it once the queue is out,
and an event after that starts a new one.
What the fake's own pages and controls do waits for its events to be
delivered. What the platform asks for through the API doesn't: as with
Stripe, the API answers first and the webhook follows a moment later. A
change to a subscription records its events in the same step as the change,
so two changes made at once are announced in the order they were made.

**Billing portal.** A portal session's `url` is
`$FAKE_STRIPE_PUBLIC_URL/stripe/billing_portal/<id>`. It lists the customer's
plans that haven't ended, with their price and when they renew. **Cancel
plan** sets one to cancel at the end of its period, as Stripe's portal does in
that mode, and **Renew plan** takes it back; each sends
`customer.subscription.updated` before the page answers. **Back** returns to
the session's `return_url`. An invoice's `hosted_invoice_url` is a page on the
fake too.

**Webhook controls** (`frontend/src/playwright/journeys/fake-stripe.ts` wraps
them):

- `POST /__stripe__/hold?object=<id>`: keep the events the object's changes
  raise (paying for a session) until the journey delivers them, as when the
  webhook reaches the platform after the user is back. Holding a checkout
  holds the events of the subscription and invoice paying it starts.
- `GET /__stripe__/events?object=<id>`: the events about an object, each with
  every delivery and the platform's status and body; `?customer=<id>` lists
  those about the customer's objects.
- `POST /__stripe__/events/<event id>/deliver`: send an event again, as Stripe
  retries one (same id and body, new signature), or a held one at last.
- `POST /__stripe__/events` with `{"type": ..., "object": "<id>"}`: a new
  event about the object as it is now, e.g.
  `checkout.session.async_payment_succeeded` for a paid session.

**Clock and objects:**

- `POST /__stripe__/subscriptions/<id>/end_period`: end an active
  subscription's current period now, as if the clock had reached it. One set
  to cancel at the period's end is cancelled
  (`customer.subscription.deleted`); any other renews for a new period with a
  new paid invoice (`subscription_cycle`; `customer.subscription.updated`,
  `invoice.paid`, `invoice.payment_succeeded`). It answers with the
  subscription and those events once they are delivered.
- `GET /__stripe__/objects/<id>`: an object as the API shows it, so a journey
  reads what Stripe holds without a key.

## Fake Postmark

`docker-compose.journeys.yml` points every backend service's Postmark client
here (`POSTMARK_API_URL=http://scripted_model:4010`, with a placeholder
`POSTMARK_SERVER_API_TOKEN`), so the email the platform sends stays in the
stack, where a journey can read it. That is notification email and Better
Auth's reset and verification emails, which the frontend hands to the
backend's `/api/auth/email/send`. The client joins its endpoints onto that
root, and `/email` replaces any path, so the fake answers at the server's root,
and only requests that carry a Postmark token: nothing else sends one.

| Platform call | What the fake does |
| --- | --- |
| `emails.send` (`POST /email`) | keeps the message and answers as Postmark does, with a `MessageID` |
| The suppression lookup (`GET /message-streams/<stream>/suppressions/dump`) | no address is suppressed |

A request with no Postmark token at all isn't the fake's: it goes on to the
scripted model, which answers 404 for a path it doesn't serve. Before the fake
keeps a message, it refuses what Postmark refuses first, in Postmark's error
shape: a request carrying only `X-Postmark-Account-Token` (401, `ErrorCode`
10), a body that isn't a JSON object (422, `ErrorCode` 402), and no sender, no
recipient or no body (422, `ErrorCode` 300). Any other call with a token gets a
404 that names it, which the platform's client raises as a `ClientError`, and a
warning in the container log.

**The inbox** (`frontend/src/playwright/journeys/fake-postmark.ts` wraps it):

- `GET /__postmark__/messages?to=<address>`: the messages sent to the address
  (To, Cc or Bcc, any case), oldest first: `to`, `cc`, `bcc`, `from`,
  `reply_to`, `subject`, `tag` (the notification type, `auth` or
  `owner_email`), `stream`, `html_body`, `text_body`, `headers`, tracking,
  `attachments` (name and type) and `submitted_at`. Without `to`, every
  message.
- `DELETE /__postmark__/messages?to=<address>`: forgets the address's
  messages. It needs the address, so journeys running at the same time keep
  theirs.

Messages live in memory for the stack's lifetime, the oldest dropped past
5,000.

## Fake PostHog

`docker-compose.journeys.yml` points every backend service's PostHog client
here (`POSTHOG_HOST=http://scripted_model:4010`, with a placeholder
`POSTHOG_API_KEY`), so every event the backend sends stays in the stack, where
a journey can read it. It also replaces real values a local `backend/.env`
may hold, so a journeys stack never sends real analytics.

| Platform call | What the fake does |
| --- | --- |
| `capture` (`POST /batch/`, gzipped or not) | keeps each event, in the order received; a batch without the project key gets PostHog's 401 |
| A flag read (`POST /flags/?v=2`) | answers, in PostHog's v2 shape, the flags a journey set for the `distinct_id` the read names (the backend's user id), only those in its `flag_keys_to_evaluate`; a flag nobody set is left out, so its read falls back to its default, as with PostHog off; a `FORCE_FLAG_<NAME>` value still wins before the read |

With the key set and no `POSTHOG_SECRET_KEY`, each backend flag read is one
such request instead of none, and `/api/feature-flags` says `configured`; an
account nobody set flags for reads them as with PostHog off.

**Flags for one account** (`setAccountFlags` in
`frontend/src/playwright/journeys/fake-posthog.ts` wraps it; the journeys
README's "Tasks" section says when to call it):

- `PUT /__posthog__/flags?distinct_id=<id>` with a JSON object
  `{flag_key: value}` sets the person's flags, replacing what was set before.
  A value is `true` or `false`, a variant key such as `"enforce"` (served
  enabled, with that variant), or a JSON object or array, served as the
  flag's payload. Anything else, or no `distinct_id`, gets a 400.
- `GET /__posthog__/flags?distinct_id=<id>`: the person's flags as set.

Set flags live in memory for the stack's lifetime.

**The inbox** (`frontend/src/playwright/journeys/fake-posthog.ts` wraps it):

- `GET /__posthog__/events?distinct_id=<id>`: the events received for the
  person, oldest first: `event`, `distinct_id`, `properties` (`$set` and
  `$set_once` among them, as the client sends them), `timestamp`, `uuid` and
  `received_at`. Without `distinct_id`, every event.
- `DELETE /__posthog__/events?distinct_id=<id>`: forgets the person's events.
  It needs the id, so journeys running at the same time keep theirs.

Events live in memory for the stack's lifetime, the oldest dropped past
50,000. The browser's PostHog never comes here: a journey that reads it
answers its host in the browser context (`analytics-capture.ts`).

## Fake MCP server

A Model Context Protocol server for the platform's MCP client
(`backend/blocks/mcp/client.py`), which workflows' MCP Tool block and
AutoPilot use. It speaks both eras the client does, each at an endpoint of its
own, under a key the journey picks so its calls are its own:

| Endpoint | Era |
| --- | --- |
| `POST /mcp/modern/<key>` | `2026-07-28`: stateless. `server/discover`, `tools/list` and `tools/call`; each request carries its version and client capabilities in `params._meta` and repeats its method (and a call's tool) in the `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name` headers, and one that doesn't gets the error the revision gives it |
| `POST /mcp/legacy/<key>` | `2025-03-26`: `initialize` starts a session (`Mcp-Session-Id`), each later request carries it, and `DELETE` ends it. A request outside a session, a modern `server/discover` included, gets a plain-text 400, as the reference SDKs answer, which is how the client tells the eras apart |

Both list the same tools:

| Tool | What a call gets |
| --- | --- |
| `add` | the sum of the numbers `a` and `b`, as text (`42`) |
| `fail` | a tool error (`isError`): "The fake MCP server refused this call on purpose." |
| `unavailable` | HTTP 503: "The fake MCP server is down for this call." |
| `hang_up` | nothing: the fake closes the connection |

A key starting `catalog-` lists 275 tools instead, about as many and as
large as Higgsfield's (667 KB): those four first, then tools named in
Higgsfield's largest name families, with `list_projects` at position 111,
where Higgsfield lists it, one tool with a 42 KB input schema
(`scene_frames`) and one with a 7 KB description (`get_presets`).
`list_projects` answers two projects; every other tool answers `ran <name>`.

`GET /__mcp__/calls?key=<key>` lists the requests made to the key's
endpoints, oldest first: the era, whether it came over TLS, the HTTP and
JSON-RPC methods, a tool call's tool and arguments, the session and
protocol-version headers, the status, how the fake answered (`result`,
`tool error`, `no session`, `unavailable`, `hung up`, `session ended`) and
the size of its answer in bytes.
`frontend/src/playwright/journeys/mcp-client.ts` wraps it. The list lives in
memory for the stack's lifetime, the oldest dropped past 5,000.

**Reaching it.** The platform refuses a private address unless an operator
trusts it, so `docker-compose.journeys.yml` gives the backend services
`TRUST_ENDPOINTS_FOR_REQUESTS=["scripted-model"]` and the fake a network
alias of that name: the URL check refuses `scripted_model`'s underscore.
AutoPilot reaches an MCP server only over https, so the fake also serves
everything on a TLS port (`SCRIPTED_MODEL_TLS_PORT`, 4443 in the stack): at
startup it makes a throwaway certificate authority and a certificate for
`SCRIPTED_MODEL_TLS_NAMES` with `openssl`, and writes the authority's
certificate to `SCRIPTED_MODEL_TLS_CA_DIR` as OpenSSL's hashed directories
name it, in place of the one its last start wrote there. That directory must
be its own: the fake refuses one holding any file it didn't write, such as the
system's authorities, and changes nothing in it. `copilot_executor` mounts
that directory and adds it to
`SSL_CERT_DIR`, so it trusts the fake besides the system's authorities. The
plain port is still the one to use from a workflow (`http://scripted-model:4010/mcp/...`);
AutoPilot uses `https://scripted-model:4443/mcp/...`.

## Run it

With the stack, add the override file:

```bash
cd autogpt_platform
docker compose -f docker-compose.yml -f docker-compose.journeys.yml up -d
```

On its own (standard library only, Python 3.10+):

```bash
cd autogpt_platform/scripted_model
SCRIPTED_MODEL_SCRIPTS_DIR=../frontend/src/playwright/journeys/model-scripts \
  SCRIPTED_MODEL_PORT=4010 python -m scripted_model
```

It listens on every address unless `SCRIPTED_MODEL_HOST` names one: its
services take no sign-in and its calls list shows what it was sent, so give
it `127.0.0.1` on a machine others can reach, as the backend's tests do.

The fake Stripe sends webhooks only when `FAKE_STRIPE_WEBHOOK_URL` and
`FAKE_STRIPE_WEBHOOK_SECRET` are set; `FAKE_STRIPE_PUBLIC_URL` (default
`http://localhost:4010`) is where the browser reaches its pages.

Tests, with the backend's environment (they use the real `anthropic` and
`openai` clients):

```bash
cd autogpt_platform/backend
poetry run pytest ../scripted_model/tests
```
