# Swap proxy

The proxy every AutoPilot sandbox egresses through. Code the model writes never
holds a real credential: it holds a placeholder such as `hsurr:github`, and this
proxy replaces the placeholder with the user's real token on the way out, in
the `Authorization` header only, and only for requests going to a host that
credential is bound to.

Ported from the credential-swapping proxy in spark-vm, adapted to serve many
users at once.

## How a connection goes

1. **Who is this?** The backend pins each E2B box's egress to this proxy with a
   per-box SOCKS5 username and secret (`backend/util/e2b_network.py`) and
   records the pair's owner in Redis. The proxy looks the username up and checks
   the secret against the stored digest. No match, no connection. The record
   also says whether this owner gets credentials swapped in at all: CoPilot
   boxes do; a block's box, which may run a graph someone else wrote, does not.
   (`swap_proxy/owners.py`)
2. **Where to?** The destination is resolved and refused if it lands in private
   address space; an allowed address is pinned so the check and the connect
   agree. (`swap_proxy/egress.py`)
3. **Open it or not?** Only hosts some credential is bound to are intercepted.
   Everything else is passed through as opaque bytes, never decrypted. A
   provider binds two kinds of host (`SUPPORTED_PROVIDERS` in
   `backend/copilot/providers.py`): `swap_hosts`, which take its token, and
   `content_hosts`, which serve back what was stored with it and never need
   the token (for GitHub, the rest of `*.githubusercontent.com`: objects,
   gists' raw files, LFS media; `raw.githubusercontent.com` and
   `gist.github.com` do take the token, for private raw files and git over
   HTTPS to a gist, so they are swap hosts). Both are intercepted and
   scrubbed; only a `swap_hosts` one is ever sent a value, because the
   credential the backend returns names only those as the hosts it may go to.
4. **Swap.** A placeholder in the `Authorization` header becomes the owner's
   value: `Bearer` and `token` (curl, `gh`) and HTTP Basic, which is what git
   sends, also for a token in the remote URL (git and curl turn URL userinfo
   into this header; it never goes out as part of the URL). A placeholder
   anywhere else (another header, the path, the query, a body, a websocket
   message) goes out literally and is audited as `refused` /
   `outside-authorization`. A body is where a provider stores things: a value
   swapped into one could be written to a gist, an issue or a blob and read
   back later in whatever encoding the provider offers (base64, hex, a git
   packfile), which no scrub can match. A value in `Authorization` is used,
   not stored. The swap everywhere else is kept (`swap_anywhere` on a
   credential) for providers that need it, and arrives with the binding
   table (SECRT-2616); nothing sets it yet. The backend is asked for values
   per user, per host and per box, and refuses hosts a credential is not bound
   to (see "What a box holds"). It also holds the box to the run's ceiling on
   connected accounts (`providers` in `CopilotPermissions`, recorded when the
   box's egress is pinned): a provider outside it comes back with no host it
   may be sent to, scrubbed but never swapped.
   (`swap_proxy/swap.py`, `swap_proxy/source.py`)
   A request that gets a value swapped in counts against a quota per box and
   per user, in a fixed window shared by every replica through Redis. Past
   either limit, or if the count cannot be taken, the request is not sent:
   the box gets a `429` (or `503`) whose body says why and when the limit
   resets, and the audit says `refused-request` / `quota-exceeded` or
   `quota-unavailable`. (`swap_proxy/quota.py`)
5. **Scrub.** A value echoed back in a text response, or in a websocket message
   from the server, is turned back into its placeholder before the box sees it,
   and so is the exact base64 of an HTTP Basic pair the proxy built, which a
   server echoing the header would send back. The values scrubbed are the
   user's current ones for that host plus any swapped into that very request,
   and the last saved one of every other connection the box was given
   (`scrub_only`): nothing is sent with it any more. The host is the one the request and the
   connection name, proven or not: over plain http too, since removing a value
   never sends one. If the backend cannot say what the user's
   values are, or says its answer is `incomplete`, a text response with a body is refused (`refused-response` /
   `resolver-unavailable`) and a server websocket message dropped
   (`refused-message`), rather than passed on unscrubbed: a value can come back
   in a response that did not ask for it, from wherever it is stored at the
   provider. The request itself has been sent by then, so a write may have gone
   through although its answer is refused. The box is told so with a `424` that
   carries the provider's status and asks to check before repeating it. A
   response that is too large, declares no length (it may never end) or is
   already partly passed on ends the connection instead, without a word.
   The scrub also runs over the body's bytes, with each value as UTF-8 and as
   UTF-16, whatever charset the body declares: a body that does not decode as
   declared is scrubbed that way instead of being let through, and one the box
   reads in another charset than the proxy did is covered too.
6. **Only what can be scrubbed.** For a box that gets swaps: no swap for
   `TRACE` / `TRACK`, whose response is the request itself (`message/http`,
   not a type the scrub reads); a `101` that is not a websocket is refused
   (`unscrubbable-upgrade`); and anything but HTTP inside a connection the
   proxy opened is closed (`refused-connection` / `not-http`) rather than
   relayed as raw bytes, which nothing scrubs. A swap also needs an HTTP/1
   absolute-form target, when one is sent, to name the verified host. Plain
   protocols the proxy never opens (ssh in the clear, say) still pass.

Every swap, scrub and refusal is one JSON line on the `swap_proxy.audit` logger,
with names and reasons, never values. A swap is recorded only for bytes that had
not left yet.

### Large bodies

The proxy holds at most 5 MiB of one body in memory (`MAX_BODY_BYTES` in
`addon.py`, the only size in the service); mitmproxy streams anything larger.
A box chooses how much it sends and, by what it asks for, how much comes back,
so the size must never decide whether a credential is protected:

| | up to 5 MiB | over 5 MiB, or growing past it |
| --- | --- | --- |
| request head (the `Authorization` header) | swapped | swapped, before anything is sent |
| text request body | not swapped (audited); with `swap_anywhere`, swapped | streamed, not swapped; with `swap_anywhere`, sent as it is and audited `body-not-swapped` |
| text response body | scrubbed | **refused**: the flow is killed; audited `refused-response` |
| binary body, either way | streamed, untouched | streamed, untouched |

The 5 MiB counts bytes on the wire, and a compressed body stands for more, so a
held body with a `Content-Encoding` has a second limit on what it may decode to:
20 MiB (`MAX_DECODED_BYTES`, four times the wire limit). The limit is enforced
while decoding (`decode.py` asks each decoder for at most that much), never by
decoding the whole body and measuring it, so a few kilobytes of gzip standing
for gigabytes cost the proxy no more than 20 MiB and are then turned away:

| a held text body that… | request (with `swap_anywhere` only) | response |
| --- | --- | --- |
| decodes to more than 20 MiB | sent as it is; audited `body-not-swapped` / `decoded-too-large` | **refused**, with the `424` above if its length was known; audited `refused-response` / `decoded-too-large` |
| is in an encoding that is not decoded (anything but `gzip`, `deflate`, `zstd`, or more than one), or is corrupt | sent as it is; audited `body-not-swapped` / `undecodable-encoding` | **refused**, likewise; audited `refused-response` / `undecodable-encoding` |

Brotli (`br`) is never decoded: a box can send a `br` body to any host, and
nothing it needs sends one, so the proxy does not run a Brotli decoder on a
box's bytes. So that responses still arrive readable, a box that gets swaps has
`br` taken out of its `Accept-Encoding` (and `br;q=0` added) on requests to a
host a credential is bound to, whose responses are scrubbed (and on every
request while the bindings cannot be read); those servers answer in gzip or
uncompressed instead. A request to such a host with no `Accept-Encoding`
(which accepts any coding) gets `br;q=0` alone, so it is answered uncompressed.
Other hosts get the header as the box sent it.

A request body the proxy will not decode may or may not name a credential;
nobody can say without decoding it. It goes out untouched, which is the safe
direction, and the head of the request is still swapped. A response the proxy
cannot read is one the box could still decode, so it is not passed on. Both
only apply to a box that gets swaps and a user with a credential for the host:
for anyone else there is nothing to swap or scrub and the body is not read.

So a `git push` with a large pack authenticates (its body is binary and
streams), and a text response too large to scrub never reaches the box. A
request body is held back only for a credential with `swap_anywhere`; by
default nothing can be swapped into it, and it streams. A body with no declared
length (chunked, HTTP/2) that is held is held until it ends or passes the
limit, so a value split across chunks is still caught.

A value is only ever swapped into an https request whose upstream certificate
mitmproxy verified for the very host the request names. If the backend cannot
be asked, nothing is swapped: the placeholder goes out literally and the request
fails at the provider, loudly and with nothing leaked.

## What a box holds

A CoPilot box behind the proxy gets, for each account its user connected, the
provider's usual variables with a placeholder in them (`GH_TOKEN` and
`GITHUB_TOKEN` for GitHub; `backend/copilot/integration_creds.py`). A
placeholder names one stored credential, `hsurr:github:<credential id>`, and
resolves only for a box that credential was **granted** to:

- Each command (`bash_exec`) is handed the credential the real token used to
  come from (the chat's pick, else the best match for the scopes asked for),
  and the backend records the grant for that box before the command runs. A
  provider with no usable credential gets its variables set empty, not left
  out, so a command never falls back to another account's placeholder from
  the box's own environment; git's helper is switched off with it.
- A new box starts with the user's default credential for each provider in its
  own environment, granted the same way, for what does not start through a
  command (the desktop's browser and terminal).
- A git credential helper, set through git's environment-variable config,
  answers for `https://github.com` with `x-access-token` and `$GH_TOKEN`: a
  `git push` over HTTPS sends the placeholder as HTTP Basic, which is swapped
  here.

The proxy asks for values per user, host and box (the proxy credential the
connection presented). The backend answers only for a live box of that user's
that gets swaps, by its own record of the box, and only with the credentials
granted to it: another of the user's accounts, or an id typed by hand,
resolves to nothing. A grant lasts as long as a paused box can, so a process a
command left running keeps working.

What is put in and what is removed are asked apart. The backend also keeps, per box
and provider, the ids of every connection the box was given (ids only, for 30 days
after the box was last used). For those that give no token now, because they were
disconnected, given to a team, taken from the expert or can't be refreshed, it sends
the last saved value as `scrub_only`: the proxy removes it from what comes back and
never puts it in. One whose saved value can't be read is logged and left out while
another login works; if none does, the answer is `incomplete`. A token that a refresh
or a new sign-in replaced isn't stored any more, so a provider joins the proxy only if
its old token stops working then. An hour after a new sign-in the backend asks the
provider to revoke it (`REVOKES_ONE_TOKEN`), unless another active connection of the
person holds the same one, or can't be read. That is an attempt, made once: the
sign-in counts even if the provider refuses, takes too long, or the backend restarts
within the hour. The old token may then still work, though nothing here stores it,
until somebody revokes it at the provider (the backend logs a warning). At a refresh
the provider has to end it: check that live before a provider joins, and before
GitHub's sign-ins start to expire (a GitHub App, or an OAuth app switched to expiring
tokens). Sign in, refresh, and ask with the old token: it has to answer `401`. The
tokens of a GitHub OAuth app without expiring tokens are never refreshed; for the
others GitHub's documentation says a refresh ends the old one.

Without the proxy (`E2B_EGRESS_PROXY_ADDRESS` empty) commands get the real
tokens as before, and the box's own environment gets nothing. Emptying the
address rolls the proxy back: a box pinned while it was set is un-pinned at
its next reconnect, its credential forgotten, so it never keeps pointing at a
proxy that is gone.

## Why a separate package

mitmproxy pins its dependencies exactly and needs Python 3.12+, and the E2B SDK
the backend depends on needs a newer `h2` than mitmproxy allows, so the two
cannot share an environment. The split is also the safer one: this is the
service that faces the internet and terminates TLS, and it has no database
access and no encryption key. It gets values from the backend one user and one
host at a time.

## Running it

```bash
poetry install
poetry run swap-proxy
```

| Variable | Default | |
| --- | --- | --- |
| `SWAP_PROXY_LISTEN_HOST` / `SWAP_PROXY_LISTEN_PORT` | `0.0.0.0` / `1080` | SOCKS5 listener |
| `SWAP_PROXY_BACKEND_URL` | `http://localhost:8012` | the backend's swap service (`SwapCredentialService`), which serves only the two calls the proxy makes |
| `INTERNAL_API_KEY` | none: required | the key the backend's services require on every internal call, so the same value as the backend's own `INTERNAL_API_KEY`. The backend derives its key from `ENCRYPTION_KEY` when that is unset, and the proxy has no `ENCRYPTION_KEY`, so a deployment with the proxy sets one explicitly on both. The proxy does not start without it |
| `SWAP_PROXY_CONFDIR` | `~/.mitmproxy` | directory the signing CA is mounted into; see below |
| `SWAP_PROXY_GENERATE_CA` | `false` | local runs only: generate a CA if the directory has none |
| `SWAP_PROXY_EGRESS_ALLOW` | empty | comma-separated private hosts or CIDRs boxes may reach anyway |
| `SWAP_PROXY_QUOTA_PER_BOX` / `SWAP_PROXY_QUOTA_PER_USER` | `1000` / `3000` | credentialed requests per box (session or expert) and per user in each window; `0` turns one off |
| `SWAP_PROXY_QUOTA_WINDOW_SECONDS` | `3600` | the quota's fixed window |
| `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_CLUSTER_HOST`, `REDIS_CLUSTER_PORT`, `REDIS_USE_ANNOUNCED_ADDRESS` | | same meaning as in the backend. The quota runs one script, under the proxy's own Redis user: besides what the credential lookup needs, that user needs `+eval +get +incr +expire ~swap:quota:*`. Without them every count fails and every credentialed request gets a `503` |

The image runs as uid and gid `10001` (the `swap-proxy` user, home
`/var/lib/swap-proxy`, which holds the default `SWAP_PROXY_CONFDIR`). The
`USER` is numeric so Kubernetes' `runAsNonRoot` can check it; set
`runAsUser`, `runAsGroup` and `fsGroup` to `10001` so the mounted CA is
readable.

### The signing CA

Every box trusts one CA certificate, and the proxy signs the certificate of
every bound host with that CA's key. The backend installs the certificate in
each box it pins to the proxy, from `E2B_EGRESS_PROXY_CA_CERT`
(`backend/util/e2b_proxy_trust.py`): the system store, a bundle for Python and
Node, and the browsers' policies. So:

- **One CA for every replica and every restart.** A replica that signed with a
  CA of its own would break TLS to every bound host inside every box, and it
  would read there as a certificate bug, not as missing provisioning.
- **Provisioned, never generated.** Create the key pair once, keep it in your
  secret store, and mount it into `SWAP_PROXY_CONFDIR` as `mitmproxy-ca.pem`
  (private key and certificate in one PEM file). If the mount is read-only, put
  `mitmproxy-dhparam.pem` beside it: it is not a secret (fixed public
  parameters mitmproxy writes out with every CA), but mitmproxy tries to create
  it when it is missing. The service **refuses to start** without the CA rather
  than let mitmproxy make one up. `SWAP_PROXY_GENERATE_CA=true` lifts that for
  a local run; `mitmproxy-ca-cert.pem` in the directory is then the certificate
  to trust.
- **The key lives in the secret store and in the running proxy, nowhere else.**
  Whoever holds it can read the traffic of every bound host. It is not in the
  image, the repository or a box.
- **Rotation is a coordinated change**: boxes must trust the new certificate
  before the proxy starts signing with the new key:
  1. Put both certificates in `E2B_EGRESS_PROXY_CA_CERT` and release it.
     Each box installs the new set on its next create or reconnect.
  2. Wait until every box running before that release has reconnected or
     stopped. E2B stops a box after 24 hours of running at most, so 24 hours
     is always enough. A box still running on the old set fails TLS to bound
     hosts once the key changes. A paused box installs the new set when it
     resumes, but a browser left open in it read its policies when it
     started: it trusts the new CA only once restarted.
  3. Switch the proxy to the new key.
  4. Drop the old certificate from the setting. Each box removes it from its
     store, bundle and browser policies, and from its NSS database, on its
     next reconnect.

### Turning it on

The backend only sends boxes here once `E2B_EGRESS_PROXY_ADDRESS` is set, and
E2B fails closed. Setting that address and provisioning the CA are **one release
step**: the proxy reachable at that address, the CA mounted into every replica,
and its certificate in the backend's `E2B_EGRESS_PROXY_CA_CERT`. Any one of them missing shows up
as every box losing either its egress or its TLS to bound hosts. A desktop
paused with a browser open before the switch gets the CA when it resumes,
but that browser read its policies when it started: it reaches bound hosts
only once restarted.

A deployment can switch the proxy on user by user: with
`E2B_EGRESS_PROXY_PER_USER=true` as well, only the boxes of users the
`e2b-egress-proxy` feature flag is on for are pinned. Each box follows its
user's flag at its next create or reconnect: one switched off is un-pinned and
gets the real tokens again, one switched on is pinned. A flag answer PostHog
did not give (no client, a failed lookup) leaves a box as it was. Without the
setting, every box behind the address is pinned.

The same address is also what switches boxes from real tokens to placeholders
(see "What a box holds"): from the moment it is set, a connected account works
in a box only through the proxy's swap, so the proxy has to be swapping, and
reaching its backend service, before the address goes out.

The same step sets the network policy around the proxy, and that policy is a
security boundary, not housekeeping. The proxy calls one backend service
(`SWAP_PROXY_BACKEND_URL`) and must be able to reach that and nothing else in
the backend: the policy is what keeps a compromised proxy away from every other
backend service.

That service is `SwapCredentialService` (`backend/copilot/swap_service.py`),
and it answers the two calls the proxy makes (`get_swap_bindings`,
`resolve_swap_credential`) and no other backend method (it also serves the
health checks and FastAPI's schema pages, as every service does): every other
backend method is on
another service's port, so a proxy that can reach only this port cannot call
it, whatever it sends. It runs beside `DatabaseManager` in the backend's `db`
entrypoint, on its own port (`SWAP_CREDENTIAL_SERVICE_PORT`, default 8012); the
policy should let the proxy reach that port and not `DatabaseManager`'s. What
the service does answer is any user's credential for a bound host, so the
proxy's own host is still to be treated as holding every user's credentials.

Two things are still to do at switch-on, and neither is in this repository:

- The policy itself, and publishing the service's port from the `db`
  deployment. Until both are in place `DatabaseManager` still answers every
  method to a proxy that can reach its port.
- A health probe on the service's own port. It is a second process in the `db`
  entrypoint and nothing restarts it: if it dies, `DatabaseManager`'s health
  check keeps passing while every swap fails.

### What one message costs the event loop

The swap and the scrub run synchronously on mitmproxy's event loop, which every
connection of a replica shares. Measured on a developer laptop (Apple silicon,
Python 3.13), one body at the 5 MiB limit, median of several runs:

| work | time |
| --- | --- |
| swap a JSON request body | 23 ms |
| scrub a JSON or plain-text response | 2-3 ms |
| scan a gzip response with nothing to scrub (decode included) | 8 ms |
| scrub a gzip response that did echo a value (decode, scrub, re-encode) | 53 ms |

That is how long every other connection on the replica waits while one such
message is handled; a box can cause it at will, one message at a time. These
are single-machine numbers, not a capacity figure: how many boxes a replica
carries has not been measured, and server CPUs will differ. The table is for
5 MiB of decoded text. A compressed body may decode to up to 20 MiB, so the
worst single message costs about four times the gzip rows.

## Tests

```bash
poetry run pytest
```

`e2e_test.py` and `e2e_tls_test.py` run the real proxy on loopback with a
hand-written SOCKS5 client in front and a local server behind; they are where
the tenant boundary is tested (wrong, stale and borrowed credentials). The
rest are unit tests, `swap_test.py` being the port of spark-vm's conformance
suite. `addon_test.py` drives the hooks with mitmproxy's own test flows for what
a hand-written HTTP/1 client cannot reach (websockets, HTTP/2 framing).

CI is `.github/workflows/platform-swap-proxy-ci.yml`. Its `pull_request`
trigger only fires for a base of `master`/`dev`/`release-*`; for a stacked PR
run it by hand: `gh workflow run platform-swap-proxy-ci.yml --ref <branch>`.

## Not here yet

- More providers: the binding table is `SUPPORTED_PROVIDERS` in the backend
  (`swap_hosts`, `content_hosts`), GitHub only. A provider is added there with
  its variables and its hosts; one that takes its key outside the
  `Authorization` header also needs `swap_anywhere`, which nothing sets.
- Path scoping: a credential can carry `allowed_paths`, but the table sets
  none, so binding is by host.
- Time-limited grants and the approval step that spark-vm has.
- E2B tunnels TCP only: DNS and QUIC leave a box without passing through here.

## Known limits

- An expert's box is shared by its chats, so it starts with the user's default
  account for each provider in its own environment (for the desktop's terminal
  and browser), and that account is granted to it. A chat on that expert that
  picked another account can still act as the default from the box. A chat's
  own box starts with the chat's pick instead.
- Images and binary bodies are neither swapped (above 5 MiB) nor scrubbed (at
  any size). What counts as text is the content type the sender declares.
- A value goes into the `Authorization` header and nowhere else. A provider
  that takes its key in another header, the query or a body cannot be used
  until the binding table opts that credential in (`swap_anywhere`,
  SECRT-2616).
- Only literal values are scrubbed, and the exact Basic pairs the proxy built.
  The same value in another encoding (base64, hex, inside an archive) is not
  recognised. With the swap confined to `Authorization`, no value is written
  into a request body through the proxy, which is how one would come to be
  stored at a provider and served back so encoded; one stored there by other
  means (by the user, say) is not caught.
- A text response over 5 MiB from a bound host is refused, not delivered, for a
  box that gets swaps. That includes content hosts: a text file over 5 MiB
  fetched from `raw.githubusercontent.com` (served as `text/plain`) does not
  reach such a box; cloning the repository still works, since git's packs are
  binary. Lifting this needs a scrub that works on a stream, not a held body.
- A compressed text response from a bound host that decodes to more than
  20 MiB, or uses an encoding other than `gzip`, `deflate` or `zstd` (or
  several at once), is refused for a box that gets swaps; a request body like
  that is not swapped (with `swap_anywhere`; otherwise it is never swapped).
  Such a box asks for no `br`, but a server that sends it anyway is refused.
- The decoded-size limit covers HTTP bodies. Websocket messages are
  decompressed by mitmproxy before the addon sees them, with no limit of ours.
- A text response with no declared length is held until it is complete, so an
  event stream from a bound host does not arrive incrementally.
- Websocket messages are swapped and scrubbed one message at a time; a value
  split across two messages is not recognised.
- While the backend cannot be asked, a box that gets swaps receives no text
  response with a body and no server websocket message from a bound host
  (each refused and audited), and nothing is swapped into its requests beyond
  the 15 s a fetched value stays cached. Binary responses still pass, as they
  are never scrubbed. Boxes that do not get swaps are unaffected. If the
  proxy has never had an answer from the backend since it started, it cannot
  tell bound hosts from others: a swapping box's TLS connections are then
  opened whatever their host, and the same refusals apply to all of them until
  the backend first answers.
- Only bound hosts are scrubbed: a provider's `swap_hosts` and the
  `content_hosts` it serves stored data back from. A value served from any
  other host passes through unread: a mirror, a CDN the provider does not
  declare, a third party the value was copied to, or an archive
  (`codeload.github.com` is not bound, as it serves only binary archives,
  which are never scrubbed wherever they come from). GitHub Pages
  (`*.github.io`) is not bound either, though it serves back what a repository
  publishes: a token committed to a Pages branch can be read back from it. The
  name is the box's to
  choose: TLS to a provider's address under an SNI that is not bound, or plain
  http with such a `Host`, is the same case. For a box that gets swaps, TLS
  with no SNI at all and plain http to a bare address are refused
  (`refused-connection` / `refused-request`, reason `no-sni`); that narrows
  the case, it does not close it.
- A body in gzip or zstd may hold at most 64 members or frames; more is
  treated as undecodable.
- A box's ceiling on connected accounts is per box, not per turn. On an
  expert's box, a turn's pin keeps only what every live session's ceiling
  allows, so turns sharing a box share the narrowest. Once a session's turn
  ends, its ceiling stops holding, so a process it left running gets the next
  turn's ceiling. A re-pin with no ceiling of its own (the desktop tool,
  turning the screen on from the UI) keeps the one on record, and so does a
  pause; with no record left (a box paused past its TTL) it keeps none until a
  turn pins its own.
- A connection stays open after its box's credential is rotated (every
  reconnect rotates it), but the backend no longer knows its box: from then on
  nothing is swapped into it, and its text responses from bound hosts are
  refused as while the backend is down, until the client opens a new one.
- The quota counts requests that get a value swapped in, nothing else. A
  request over it whose body turns out to stream (a large `git push`) cannot
  be answered with the `429`: it goes out with its placeholder, no value in
  it, and the provider refuses it; the audit still says why. A request with no
  body to stream (an HTTP/2 `GET` has no length either) is answered. A body
  swapped while it streams, and a websocket message a box sends after its
  upgrade was counted, are not counted (`swap_anywhere` only, for both).
- NAT64 (`64:ff9b::/96`, and its local-use prefix) and 6to4 addresses are judged
  by the IPv4 address they carry. Teredo and operator-chosen NAT64 prefixes are
  not recognised.
