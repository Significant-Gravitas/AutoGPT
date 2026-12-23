# OAuth Flow — Shim Authentication

> **Status**: Implemented in the shim and in the platform. The platform's
> public-client support that it needs merged into `dev` with
> [#13050](https://github.com/Significant-Gravitas/AutoGPT/pull/13050)
> ([Public-client support](#public-client-support-a-platform-prerequisite)).

The shim authenticates using AutoGPT's **existing OAuth 2.0 provider infrastructure** —
the same system used by third-party app integrations. No new auth infrastructure needed.

## Why Not Device OAuth?

AutoGPT already runs a full OAuth 2.0 Authorization Server:
- `/auth/authorize` — authorization endpoint
- `/api/oauth/token` — token endpoint
- `introspect_token()` — token validation
- Authorization Code + PKCE flow already implemented

Device OAuth would be redundant. The shim registers as an OAuth app and uses
Authorization Code + PKCE with a localhost redirect URI.

---

## Registration (One-Time)

The shim is a first-party public OAuth application registered in the AutoGPT
platform. It uses Authorization Code + PKCE and has no client secret.

```
Client ID:     autogpt-local-executor (well-known)
Client type:   public (PKCE; no client secret)
Redirect URI:  http://localhost:{port}/callback   where {port} ∈ 41899..41910
Scopes:        CONNECT_LOCAL_EXECUTOR
Grant types:   authorization_code, refresh_token
```

Ports 41899–41910 (12 ports) are reserved for the shim's local callback
server. The shim binds the first free port in that range, from
`oauth_redirect_port` on and never past 41910, so a busy 41899
(held by another app, a stale shim process, or a developer's local dev
server) doesn't break first-time auth. The platform's OAuth client
registration MUST accept all ports in this range as valid `redirect_uri`
values for `client_id=autogpt-local-executor` — registering only 41899
would defeat the fallback. A configured `oauth_redirect_port` outside the
range is the only port the shim tries, since no other is known to be
registered, and sign-in through it works only once the deployment's operator
has added `http://localhost:<port>/callback` to the OAuth app's redirect
URIs; otherwise pick a port in the range. The listener is bound to loopback only:
`127.0.0.1`, and where the machine has IPv6, `::1` on the same port, since
a browser may try `localhost` as either; never `0.0.0.0` or `::`. A port
another program holds on either address (on `::1`, or on every address
through a dual-stack socket) is skipped, so the redirect can't reach it.
See [CROSS_PLATFORM.md → OAuth callback port](CROSS_PLATFORM.md#oauth-callback-port).
The server takes one connection at a time, so each read waits at most 10
seconds and a whole request at most 20 before the connection is dropped: a
browser's preconnect that never sends, or a client that sends a byte now and
then, can't hold off the redirect. A request to `/callback` whose `state` isn't
this sign-in's is refused with 400 and doesn't end the wait, so neither a tab
left from an earlier attempt nor a page that requests the URL can end the
sign-in. On Windows the server takes its port exclusively
(`SO_EXCLUSIVEADDRUSE`), so a port another program listens on counts as busy
and the next one is tried.

What the server answers a request to `/callback` with is the last page of the
sign-in, and the only one this computer serves (`sign_in_pages.py`). There is
one for a sign-in that was approved and one for each way the browser can come
back without one: refused, unfinished, or not this sign-in's. Each is whole in
one answer, since the server closes once it has its answer: AutoGPT's logo, a
heading and a sentence, with the page's own style and one line of script
allowed by their hashes in a `Content-Security-Policy` that allows nothing
else. The script takes the query, and with it the one-time code, out of the
address bar. Nothing the request carried is written into a page. The approved
page is sent when the code arrives, before it is exchanged, so it says the
computer is being connected and not that it is; it links to the site the
sign-in pages are on, as the way back to a chat.

### Operator setup (per-environment)

Each platform deployment registers the app once, in its own database. The
registration, the sign-in and the refresh all need the platform's
public-client support, which a deployment has from #13050 on (see
[Public-client support](#public-client-support-a-platform-prerequisite)).

**On a self-hosted install, automatically.** `setup-autogpt.sh` (and
`setup-autogpt.bat`) register the app once the backend answers, by running
`python -m backend.cli.register_local_executor_app` in the `rest_server`
container (`poetry run register-local-executor-app` from
`autogpt_platform/backend`). No account exists yet at that point, so the app
has no owner. It is the same definition as below, and running it again changes
nothing. The platform knows the app by its client ID, the one its Local PC
setting names, so it never takes it for a client that registered itself: it
may grant `CONNECT_LOCAL_EXECUTOR`, it keeps working with self-registration
turned off (`OAUTH_DYNAMIC_CLIENT_REGISTRATION=false`), and the 30-day cleanup
of idle ownerless apps skips it. If the step fails, the installer says so and
the platform still works; run the command again, or use the admin area.

**From the admin area.** An administrator opens **Admin › OAuth Apps**
(`/admin/oauth-apps`). The **Local PC sign-in** card at the top says whether
a computer can sign in to this deployment. When the app isn't registered, the
card's **Register the Local PC app** button registers it, owned by that
administrator's account, from the one definition in the platform
(`backend/api/features/local_executor/oauth_app.py`): the well-known client
ID, a public client, the `CONNECT_LOCAL_EXECUTOR` scope and all twelve
callback URIs. On a self-hosted instance, make your account an administrator
first (`autogpt-admin promote you@example.com`, see the platform's getting
started guide).

The app belongs to the account that registers it (the installer's has no
owner, and is not affected by this), so register it from an
account that will stay. That account can't be erased while other accounts
are signed in through the app: the erasure stops and asks for the app to be
moved to another owner first, which today is a change to
`OAuthApplication.ownerId` in the database. With nobody else signed in, the
app is deleted with the account, and the card says **Not registered** again.

The card also reports a registration that can't work (turned off, registered
as a confidential client, a missing scope, grant type or callback port) and
notes what differs without stopping sign-in (an extra scope, or a callback
that is not on the computer signing in). Registering never changes a row that
is already there. An app that is turned off, or lacks a scope or a callback
port, is corrected from its row in the list on the same page. One registered
as a confidential client, or without a grant type, can't be: neither is
changed after registration, so delete that app in the list (which signs out
every computer connected through it) and register it again from the card.
The card says which of the two applies. Preview deployments get the same
registration from their seed.

**Without the admin area.** The `oauth-tool` CLI inside the backend
container prints SQL for the same row:

```bash
poetry run oauth-tool generate-app \
    --name "AutoGPT Local PC Connection" \
    --client-id "autogpt-local-executor" \
    --public \
    --description "AutoGPT on a computer you connect, so Otto can work in the folders you choose there." \
    --redirect-uris \
      "http://localhost:41899/callback,http://localhost:41900/callback,\
http://localhost:41901/callback,http://localhost:41902/callback,\
http://localhost:41903/callback,http://localhost:41904/callback,\
http://localhost:41905/callback,http://localhost:41906/callback,\
http://localhost:41907/callback,http://localhost:41908/callback,\
http://localhost:41909/callback,http://localhost:41910/callback" \
    --scopes "CONNECT_LOCAL_EXECUTOR"
```

The command prints SQL containing the well-known public client ID and an
`isPublic=true` marker. Replace `YOUR_USER_ID_HERE`, execute it once per
environment, and keep every callback URI in the registration. The SQL names
no schema: where the tables are not in the connection's default schema
(AutoGPT's are in `platform`), set the search path first or qualify
`"OAuthApplication"` and `"APIKeyPermission"`.

Self-hosters that choose another ID configure it on both sides: the executor
with `AUTOGPT_SHIM_OAUTH_CLIENT_ID`, and the platform with
`CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID`, which is also the ID the admin card
checks and registers. The platform reads an ID as a client ID metadata
document's address when it is an `https` URL in canonical form: a lowercase
host, a path other than `/`, and no credentials, fragment or `.`/`..`
segments. It takes an app with no owner under such an ID for that document's
client, so the installer's command registers nothing under one and exits with
an error; register the app from the admin area instead, which gives it an
owner. Once an admin's app holds the ID, the command leaves it and reports it
registered. If an app with no owner already holds the ID, delete it in the
admin area first, which revokes its codes and tokens (every computer signed in
through it signs in again), or set the ID to one that is not such an address.
Any other ID, a URL in another form included, is registered as usual.

### Public-client support (a platform prerequisite)

The shim's client has no secret. The platform side that accepts such a
client merged into `dev` with #13050
(https://github.com/Significant-Gravitas/AutoGPT/pull/13050).
A deployment older than that has no `OAuthApplication.isPublic`, its
`validate_client_credentials` always checks a client secret, and its
`oauth-tool` has no `--public`: there the client above can't be registered,
and the shim can neither sign in with it nor refresh. From #13050 on:

`OAuthApplication.isPublic` (added in migration
`20261102120000_add_oauth_application_is_public`) and the
`validate_client_credentials(..., code_verifier=...)` short-circuit
together implement the OAuth 2.1 best-practice for desktop / mobile /
SPA clients (PKCE, no client_secret).

- Confidential client (default, `isPublic=false`): `client_secret` is
  required as before. No behavior change.
- Public client (`isPublic=true`): `client_secret` is ignored;
  `code_verifier` is required and is the only credential. The PKCE
  challenge/verifier check still happens in `consume_authorization_code`
  (which compares the verifier against the stored code_challenge).

The `oauth-tool generate-app --public` command sets this field for new shim
registrations. Existing registrations can be migrated with `UPDATE
"OAuthApplication" SET "isPublic" = true WHERE "clientId" = '<id>'`.

Introspect (`/api/oauth/introspect`) remains confidential-auth-only. Revoke
(`/api/oauth/revoke`) accepts this registered public client without a secret,
binds each token to the client before revoking it, and returns the RFC 7009
non-disclosing success response. `autogpt-shim revoke` revokes the access and
refresh tokens for the configured deployment before clearing that deployment's
keychain record. Other deployments' records are not removed. The platform also pushes a
`SESSION_REVOKED` frame to a connected shim (see `PROTOCOL.md`).

---

## First-Time Auth Flow

```
User                    Shim                         AutoGPT Platform
 |                       |                                |
 | autogpt-shim auth     |                                |
 |---------------------->|                                |
 |                       | 1. Generate code_verifier      |
 |                       |    code_challenge = S256(cv)   |
 |                       |                                |
 |                       | 2. Spin up localhost:41899      |
 |                       |                                |
 |                       | 3. Open browser →              |
 |                       |    /auth/authorize?             |
 |                       |      client_id=autogpt-local-executor
 |                       |      redirect_uri=http://localhost:41899/callback
 |                       |      code_challenge=...        |
 |                       |      scope=CONNECT_LOCAL_EXECUTOR
 |                       |      computer_name=alices-laptop
 |                       |                                |
 |     [Browser opens]   |                                |
 |<====================================================-->|
 |     [User logs in and approves scopes]                 |
 |                       |                                |
 |                       |<-- GET /callback?code=AUTH_CODE
 |                       |                                |
 |                       | 4. POST /api/oauth/token        |
 |                       |      grant_type=authorization_code
 |                       |      code=AUTH_CODE            |
 |                       |      code_verifier=...         |
 |                       |                                |
 |                       |<-- {access_token, refresh_token, expires_in}
 |                       |                                |
 |                       | 5. Store tokens in OS keychain |
 |                       |    (keyring library)           |
 |    Auth complete       |                                |
 |<----------------------|                                |
```

### The computer's name on the approval page

The address the shim opens also carries `computer_name`: the label HELLO
sends as `display_name`, which is the hostname unless the person set
another, so the approval page and the folder dialog call the computer the
same. `auth`, `connect` and the apps all sign in this way.

**Which names are shown.** One rule decides, and the shim and the page both
apply it. A name is shown if it is:

- 1 to 128 characters, not counting space around it;
- written only with letters of any script and the marks that belong to
  them, digits, the plain space, an apostrophe (`'` or `’`), and
  `- _ . ( ) & + , #`;
- with nothing in it that shows as nothing or changes the order of what is
  shown: no control or format character, no zero-width character, no
  direction mark, no filler or variation selector;
- with nothing in it that could pass for a closing quotation mark, two
  apostrophes side by side included.

So a hostname, "Nick's PC", "R&D-laptop #2" and a name in Japanese, Arabic
or Hindi are shown. A name with a tick, an arrow, an emoji, a slash, a
quotation mark or markup in it is not shown at all, and is not cleaned up
into one that is.

The shim leaves a name the page would not show out of the address, so such
a name reaches no server (`computer_name.py`). The page is the one that
decides, since anyone can write an address: it applies the rule again to
what it is given (`plainComputerName` in the frontend's
`src/lib/computer-name.ts`). The two copies of the rule are held to the
same answers by one list of sample names that a test on each side reads
(`autogpt_platform/frontend/src/lib/__tests__/computer-name-samples.json`).
Python and a browser know different versions of Unicode, so a letter newer
than one of them can be sent and not shown, or the other way round.

**What the platform does with the name.** It is the asker's own word:

- Before the page loads, the platform sends the browser to the same address
  without `computer_name` and keeps the name in a cookie that only the
  approval page is given, for ten minutes and for that one request (it is
  kept beside the request's PKCE challenge). A hostname often carries a
  person's name, and a page's address is what analytics records of it; this
  way the address the page loads at never has the name. The first request
  does reach the server that serves the page, as every address does.
- The page shows the name in a tag of its own under "AutoGPT wants to use
  this computer", never inside a sentence, and only on the page for
  AutoGPT's own app. It writes it in quotation marks, on one line, whole up
  to 32 characters and cut with an ellipsis past that: room for a name, and
  not for a message.
- The page still says to continue only for a sign-in the person just
  started on this computer. A name proves nothing about who is asking.

A platform older than this ignores `computer_name`, and a shim older than
this sends none: either way the page is the one that names no computer. An
older platform also leaves the name in the address its page loads at, so
it is recorded wherever that deployment records addresses.

---

## WebSocket Connection Auth

On every WebSocket connect, the shim includes the access token:

```
GET /ws/local-executor                 # persistent machine control
GET /ws/local-executor/{session_id}    # activated per-chat data channel
Authorization: Bearer {access_token}
```

Platform validates via `introspect_token(access_token)`:
- Checks token not expired
- On data channels, checks token belongs to the session owner
- On the control channel, registers the online machine under the token's user
- Checks `CONNECT_LOCAL_EXECUTOR` scope present (HTTP 403 without it)
- Returns user_id for the session

---

## Token Refresh

The shim refreshes using the stored `refresh_token` exactly once when the
initial WebSocket upgrade returns 401. An initial 403 is treated as a terminal
session-authorization denial and never rotates credentials. If the post-refresh
retry returns 401 or 403, startup terminates instead of entering the reconnect
loop. The refresh is forced even while the rejected access token remains in the
keychain. Like the sign-in, it sends no client secret, so it too needs the
platform's [public-client support](#public-client-support-a-platform-prerequisite).
- On refresh failure (expired refresh token), prompt user to re-auth via CLI: `autogpt-shim auth`
- The platform rotates the refresh token on every exchange, so once one goes
  through, the token the keychain holds is used up, and the platform treats
  it sent again as reuse and revokes the sign-in. So the stored sign-in is
  changed one step at a time, across processes
  ([below](#one-change-at-a-time-across-processes)).
- A new pair the keychain fails to store (locked meanwhile, say) is kept in
  memory and stored by the next try, which doesn't exchange again. The shim
  retries in the same process, since a restart would lose the pair, and it
  keeps the stored sign-in's turn with the pair, so that no other process
  reads the used-up token and sends it.
- A refreshed pair, kept or new, is stored only while the keychain still
  holds the refresh token its exchange used up. With the turn held, nothing
  else changes the record meanwhile. Where the lock file can't be used
  (below), this look at the keychain is what keeps a sign-in stored during
  the exchange, and keeps a record `autogpt-shim revoke` removed from coming
  back; the keychain has no compare-and-replace, so there the shim reads
  the record and writes the pair back to back in one thread, and a sign-in
  stored in the moment between that read and that write is still replaced.
- A session stopped while its refresh waits for the token endpoint (a chat's
  session detached, say) doesn't drop the answer: the refresh runs on in a
  task of its own, holding the refresh lock and the turn, and stores the new
  pair.
- A shim that is stopped while a refresh waits for the token endpoint waits
  for the answer before it exits, and stores the new pair: for 30 s at most,
  the time an exchange has, and for less where what stops it ends the
  process sooner (10 s under launchd, 5 s for the tray program's stop: see
  [What a stop waits for](CROSS_PLATFORM.md#what-a-stop-waits-for)). Once
  the shim is stopping, a refresh that has sent nothing sends nothing, and
  is left to the next start. A shim whose process is ended at once (the
  Windows task's end, a kill) loses the answer, as it does one that never
  arrives (a timeout after the platform rotated the token) and a pair it
  kept and hadn't stored yet, and then needs `autogpt-shim auth`.
- An answer that never arrives is retried all the same, with the token the
  keychain holds: the shim can't tell a request the platform never took,
  whose retry succeeds, from one it took, whose retry the platform refuses
  as reuse, and not retrying would end the sign-in in both cases. Where the
  request may have arrived (anything but a connection that was never made),
  the retry's message says that it may be refused and that
  `autogpt-shim auth` is then needed.

### One change at a time, across processes

A deployment's sign-in is one keychain record, and every shim process of the
account shares it: a second daemon (the service, and a `start` run by hand),
`autogpt-shim auth`, `autogpt-shim revoke`. What changes the record takes its
turn:

- a refresh, from reading the stored pair to storing the new one;
- a sign-in, while it stores its pair;
- a sign-out, from reading the tokens it revokes to removing the record.

So two processes never send the same refresh token: the one that waited
finds the pair the other stored and connects with it, sending no exchange
of its own. A sign-in or a sign-out never lands between a refresh's look at
the keychain and its write. And a sign-out that waited for a refresh revokes
the pair that refresh stored, not the one it used up.

The turn is an exclusive lock on a lock file named for the record,
`.oauth_v1_<digest>.lock`, in `AUTOGPT_SHIM_FALLBACK_DIR` (default
`~/.autogpt-local-executor`), beside the audit key's lock. It is created
`0600` (on Windows it keeps its folder's access, as the audit log does),
holds nothing, and stays there. It is in the person's own folder
because every process of the account has to take the same file, whatever
config file or audit log each was started with.

- A process waits up to 60 seconds for its turn, trying every 50 ms rather
  than blocking on the lock. One that still doesn't have it changes nothing:
  a refresh sends no exchange and is tried again, as one that found the
  keychain locked is, and `auth` and `revoke` stop and say that another
  process is still changing the sign-in.
- The turn is held across the exchange with the platform, so an exchange
  gets 30 seconds in all, and so do a sign-out's revocations. Past that the
  refresh fails as one whose endpoint couldn't be reached does, and is tried
  again.
- A sign-in or a sign-out stopped part way (Ctrl+C while the keychain asks
  the person, say) keeps its turn until its keychain call is over, since
  stopping the wait for that call doesn't stop the call. Let go sooner, the
  turn went to another process, whose sign-in the late call then replaced
  or removed.
- While a process keeps a refreshed pair it couldn't store, it keeps the
  turn too. Until it stores the pair, or stops, another process's refresh
  waits and is tried again, and `auth` and `revoke` stop as above. A sign-in
  can then be stored once that process has stored its pair or been stopped.
- Where the lock file can't be made or locked at all (a folder the shim
  can't write to, a filesystem without file locks), the shim says so once
  in its log and goes on without it, so that a sign-in and a refresh still
  work. There the processes of one account take turns only within each
  process: two for one deployment that refresh at the same moment can each
  send the stored refresh token, which ends the sign-in. Run one process
  for the deployment, or set `AUTOGPT_SHIM_FALLBACK_DIR`, to the same value
  for every process of the account, to a folder that takes file locks.

Tokens stored in OS keychain:
- macOS: Keychain Services via `keyring` library
- Linux: Secret Service (GNOME Keyring / KWallet) via `keyring`
- Windows: Windows Credential Manager via `keyring`

### Deployment-bound credentials

Access and refresh tokens are stored together in a versioned keychain record.
Its key is derived from the configured backend base, OAuth client ID, browser
authorization URL, token/revocation endpoints, and WebSocket base. The same
endpoint metadata is checked when reading the record. Backend path prefixes
such as `/backend` remain part of the identity. Host casing, default ports,
equivalent HTTP/WebSocket base schemes, and trailing base slashes do not create
duplicate identities; different hosts, non-default ports, clients, and endpoint
paths do. The per-chat session ID is not part of this shared machine credential.

With nothing configured, the deployment is the hosted AutoGPT platform: the
backend `https://backend.agpt.co`, and the browser authorization base
`https://platform.agpt.co/auth`. Those are the two URLs the platform's setup
card passes as `--platform-url` and `--platform-oauth-url`, so a sign-in made
with the card's command and one made with no flags are the same deployment:
one keychain record, and one lock file for its turn.

Split frontend/backend deployments are supported: `--platform-oauth-url` selects
the browser authorization base while `--platform-url` selects the backend.
Without `--platform-oauth-url`, the authorization base goes by the backend.
For the hosted backend it is the hosted one above, whether the backend was
left to the default or named, in any spelling that counts as the same
backend. For any other backend it is `<platform_url>/auth`, so a platform you
name yourself is never signed in to through the hosted platform's pages.
Explicit OAuth or WebSocket overrides are bound when authenticating. Changing
one does not authorize sending previously saved tokens to the new destination:
authenticate again with the intended configuration. OAuth requests do not follow
HTTP redirects; WebSocket redirects, including same-origin path changes, are
rejected. A destination change while the daemon or OAuth flow is running is a
terminal authentication error, not a refresh attempt against the new endpoint.

Use the same persistent configuration for every command. A `--config` that
names no file is an error rather than a quiet fallback to the defaults:

```bash
autogpt-shim --config /path/to/config.toml auth
autogpt-shim --config /path/to/config.toml start
autogpt-shim --config /path/to/config.toml revoke
```

Older releases used global `access_token` and `refresh_token` keychain entries
without deployment metadata. Their origin cannot be inferred safely. The shim
never forwards, migrates, or deletes those legacy entries automatically. Startup,
refresh, and revocation fail closed if only legacy credentials are available,
with instructions to authenticate explicitly. Successful `auth` creates a new
scoped record and leaves legacy entries untouched. Revoke the legacy authorization
at its original platform deployment; after doing so, remove the old entries using
the OS credential manager if desired. A corrupt or mismatched scoped record also
requires explicit authentication rather than falling back to legacy credentials.

---

## Scope

The public shim client requests `CONNECT_LOCAL_EXECUTOR`, the AutoGPT
`APIKeyPermission` for exactly this connection. It grants nothing else: no
External API tools, and API keys cannot carry it. The WebSocket handshake
requires that scope in addition to an active access token and session
ownership. A token without the scope is refused with HTTP 403, and the shim
asks for `autogpt-shim auth` to be run again. Individual executor capabilities
are decided apart from the scope: by shim configuration (shell and computer
use are on unless turned off there), HELLO capability advertisement,
platform feature flags, and the per-session computer-use consent gate.
