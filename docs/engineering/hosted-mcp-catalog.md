# Maintaining MCP Integrations

[`mcp_catalog.json`](../../autogpt_platform/backend/backend/integrations/mcp_catalog.json) defines the official services shown in Integrations and the AutoPilot MCP guide. [`mcp_catalog.py`](../../autogpt_platform/backend/backend/integrations/mcp_catalog.py) validates the records and exposes them through `get_mcp_catalog()`.

## Add or update a service

- Keep a stable `mcp_...` ID and link directly to the vendor's setup documentation.
- Describe the server's purpose and required plan, admin approval, region, endpoint, and credentials in `description` and `setup_instructions`.
- Choose the connection setup that matches the vendor's server; see [Choose how users connect](#choose-how-users-connect).
- Order the supported `auth_methods` by preference; the first method is selected initially. Choices are `oauth`, `bearer`, `basic`, and `none`.
- Say where the vendor mails its users from, in [`inbox_discovery/catalog.py`](../../autogpt_platform/backend/backend/integrations/inbox_discovery/catalog.py), so the onboarding inbox scan can find a `hosted` service with a sign-in. Set `mails_outsiders` when people without an account hear from the vendor too, such as a shop's buyers. When its mail can't tell who uses it, give the reason in `_LEFT_OUT` in `catalog_test.py` instead.
- Set `oauth_server_url` when the vendor supplies a separate signed-in endpoint.
- Set documented `oauth_scopes` to cover what the server's tools need, write scopes included. The vendor refuses any call the grant doesn't cover, and whether a covered call asks first is the effect map's job, so don't withhold write scopes to prevent changes. An empty list omits the scope parameter; omission/null uses discovery defaults, which are the resource's `scopes_supported`, else the authorization server's.
- Set `oauth_request_all_scopes` instead when the resource lists only a minimum and adds the rest through step-up authorization, which our client doesn't do. Sign-in then requests every scope the authorization server advertises, so the list can't go stale, and the vendor's consent screen lets the user narrow it. Example: Cloudflare.
- List the server's tools in [`mcp_effects.json`](../../autogpt_platform/backend/backend/integrations/mcp_effects.json) as `read`, `external` or `irreversible`, named exactly as the vendor's published tool list names them. Pick the more cautious class when the docs are unclear. Map a catch-all tool that both reads and writes, such as Cloudflare's `execute`, as `external`: `irreversible` would mark every read as permanent and rule out approving several calls at once.
- What a class does depends on the approval gate. Where the gate is on for the person (`copilot-auto-mode` serves `enforce`), an `external` or `irreversible` tool, or one the map leaves out, asks first unless the person's own settings let it run, or the tuned judge does where it decides for them. Where the gate is off, or only records its decisions (`shadow`), [`mcp_review.py`](../../autogpt_platform/backend/backend/copilot/capabilities/mcp_review.py) decides instead: only an `irreversible` tool, or a left-out tool whose name looks like a write, asks first, so an `external` tool runs without asking, a catch-all's writes included.

## Choose how users connect

Match the entry to where the vendor runs its MCP server. Every URL must be a public HTTPS URL.

- **One public URL for every customer:** use `connection_mode: hosted` with `server_url`. The connect dialog shows the URL locked, and AutoPilot uses it. Examples: PostHog, Notion.
- **One public URL, and the service can also be self-hosted:** use `hosted` with `server_url` and `allow_custom_url: true`. The dialog opens on `server_url`, and users can replace it with their own instance's URL. AutoPilot still uses `server_url`. Say in `setup_instructions` how to connect a self-hosted instance, including any sign-in setup it needs. Example: OpenSEO.
- **A separate URL per region:** use `connection_mode: custom` with one `server_url_options` entry per region and no `server_url`. Users pick their region, and the picker's **Custom URL** option covers self-hosted instances. Prefer this to one entry per region. Don't make it a hosted entry that defaults to one region, because users in the other regions would connect to the wrong one. Examples: Amplitude, Langfuse.
- **A URL unique to each customer account:** use `connection_mode: custom` with no `server_url` and no options. Say in `setup_instructions` where users find their URL. The dialog opens with an empty URL field. Examples: Chargebee, Sourcegraph.

Both `custom` setups show **Setup required** in the integrations list. AutoPilot tells users to add their URL under Settings → Integrations before it can use the server.

## Servers that need an app registered in advance

Some vendors' authorization servers offer no registration endpoint and only accept an OAuth app registered with them beforehand (Slack, HubSpot, Asana, Xero). Sign-in uses the platform's own app for these:

- Register the app with the vendor under the team's account: one for dev with the redirect URL `https://dev-builder.agpt.co/auth/integrations/mcp_callback`, and one for production with `https://platform.agpt.co/auth/integrations/mcp_callback`.
- Add `<vendor>_mcp_client_id` and `<vendor>_mcp_client_secret` to `Secrets` in `backend/util/settings.py`, and leave both blank in `backend/.env.default`. When the platform's app for that vendor's blocks also works with its MCP server, as Xero's does, reuse the blocks' settings instead and add the MCP redirect URLs to that app. A shared app ties the two kinds of connection together at the vendor. When revoking a token there would end the blocks' connections too, set `revokes_tokens=False`, so disconnecting the MCP connection only forgets its tokens. Xero needs this, because revoking disconnects every organisation the same Xero user connected. Removing a block connection can still end the MCP connection to that account, as Xero keeps one connection per user and organisation.
- Add the server's host to `PREREGISTERED_APPS` in `backend/api/features/mcp/oauth_registration.py`, with the hosts its authorize and token endpoints are on. Sign-in sends the client secret only to those hosts.
- Give each deployment the client ID as a plain setting and the secret sealed. Until both are set, sign-in answers that it isn't set up on this platform yet.
- Before listing the server, sign in with each app, list the tools and make one read. Also try a redirect URL the app doesn't have, and check that the vendor refuses it.

## Validate the change

Check the vendor's current endpoint and authentication contract. Verify initialization and tool listing with the MCP client, then a benign read using the intended permissions. For OAuth, check registration, consent, and refresh with the deployment's callback and an authorized test account.

Update affected catalog, provider, guide, and page integration tests. Cover changes to region selection, custom URLs, token handling, or optional grants. Regenerate API types when the metadata schema changes, and run the relevant backend and frontend checks.
