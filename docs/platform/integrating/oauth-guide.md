---
description: Use OAuth 2.0 with PKCE to call the AutoGPT Platform API for your users, add Sign in with AutoGPT, or send users through the Integration Setup Wizard.
layout:
  description:
    visible: false
---

# AutoGPT Platform OAuth Integration Guide

This guide explains how to integrate your application with AutoGPT Platform using OAuth 2.0. OAuth can be used for API access, Single Sign-On (SSO), or both.

For general API information and endpoint documentation, see the [AutoGPT Platform API](api-guide.md) guide and the [API reference](api-reference.md).

## Overview

AutoGPT Platform's OAuth implementation supports multiple use cases:

### OAuth for API Access

Use OAuth when your application needs to call AutoGPT APIs on behalf of users. This is the most common use case for third-party integrations.

**When to use:**

- Your app needs to run agents, access the store, or manage integrations for users
- You want user-specific permissions rather than a single API key
- Users should be able to revoke access to your app

### SSO: "Sign in with AutoGPT"

Use SSO when you want users to sign in to your app through their AutoGPT account. Request the `IDENTITY` scope to get user information.

**When to use:**

- You want to use AutoGPT as an identity provider
- Users already have AutoGPT accounts and you want seamless login
- You need to identify users without managing passwords

**Note:** SSO and API access can be combined. Request `IDENTITY` along with other scopes to both authenticate users and access APIs on their behalf.

### Integration Setup Wizard

A separate flow that guides users through connecting third-party services (GitHub, Google, etc.) to their AutoGPT account. See [Integration Setup Wizard](#integration-setup-wizard) below.

## Prerequisites

Before integrating, you need an OAuth application registered with AutoGPT Platform. For AutoGPT Cloud, contact the AutoGPT team. On a self-hosted instance, an administrator registers one under **Admin › OAuth Apps** (`/admin/oauth-apps`), choosing a confidential client for a server that can keep a secret or a public one for an app that can't. The Local PC app that `autogpt-shim auth` signs a computer in through (client ID `autogpt-local-executor`) needs none of this on an install made with `setup-autogpt.sh` or `setup-autogpt.bat`: the installer registers it, without an owner, and registering again changes nothing. It is still the instance's own app, known by its client ID, and not a client that registered itself, so the limits on those below don't apply to it. On another install, run `poetry run register-local-executor-app` in `autogpt_platform/backend`, or press **Register the Local PC app** on the admin page. Without the admin area, `poetry run oauth-tool generate-app` in `autogpt_platform/backend` prompts for the details and prints the SQL to add the app. Either way you get:

- **Client ID** - Public identifier for your application
- **Client Secret** - Secret key for authenticating your application (keep this secure!). Only a confidential client gets one; a public client has no secret and authenticates with PKCE alone
- **Registered Redirect URIs** - URLs where users will be redirected after authorization

A client can also register itself at `POST /api/oauth/register` ([RFC 7591](https://www.rfc-editor.org/rfc/rfc7591)), as MCP clients do. Such a client is public: it gets no secret, omits `client_secret` when it redeems a code, and must use `S256` PKCE. Its redirect URIs can be `https` on any host but the instance's own, `http` on the loopback interface on any port, or a desktop app's private-use scheme: one with a dot, such as `com.example.app:`, or Cursor's `cursor:`. A scheme the browser handles itself, such as `javascript:` or `data:`, is never a redirect URI, for any app, and neither is one of the operating system's, such as `x-apple.systempreferences:` or `microsoft.windows.camera:`. An `https` or `http` redirect's host, for any app, must be written as a browser writes it: lowercase, with no trailing dot or percent-encoding, and an IP address in its usual form, so not `2130706433` or `[::ffff:7f00:1]`. On a self-hosted instance, an app registered with a host written another way before this rule, such as one with a trailing dot, no longer matches that redirect URI: register it again in its usual form. A `client_name` that claims Claude, Anthropic, ChatGPT, OpenAI, Antigravity, AutoGPT or Otto, even spelled with lookalike letters from other alphabets, is refused (`invalid_client_metadata`) when a redirect URI goes to a website that isn't that name's own, and a name claiming two brands needs both to own it. AutoGPT and Otto own no website: beside a brand they read as this server's name, as in "Claude (autogpt)", and on their own they're refused for any website. The check errs toward refusing: `I`, `l` and `1` read alike, so "OpenAL" counts as OpenAI, and a word that starts with one of the longer names counts as it, so "Claudette" counts as Claude. The client can request only the permissions the [MCP server's tools](mcp-server.md#tools) need: a `scope` with any other is refused, and a client that names none gets all of those. `offline_access` is ignored, here and when signing in, since every sign-in gets a refresh token. A client whose redirect URIs are all one verified client's callbacks, listed exactly in `OAUTH_VERIFIED_CALLBACK_CLIENTS` (by default Google Antigravity's Remote Agents), is shown on the consent page under that client's name and its callback's host, marked Verified, and counts against [limits of its own](../rate-limits.md#mcp-clients-registering-themselves). A registration that goes 30 days without an authorization or a token is deleted, and the client registers again; the Local PC app is never deleted this way. The instance's `/.well-known/oauth-authorization-server` document lists the registration endpoint when it is on. A self-hosted instance can turn self-registration off with `OAUTH_DYNAMIC_CLIENT_REGISTRATION=false`; clients that registered themselves then can't sign in.

A client can instead use an https URL as its `client_id` ([Client ID Metadata Document](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-client-id-metadata-document-00)), and the authorization server metadata says so with `client_id_metadata_document_supported`. AutoGPT fetches the JSON document at that URL when a sign-in starts. It reads at most 10 KB, follows no redirect, never reaches a private address, and reuses the document for its `Cache-Control` max-age, between 5 minutes and a day. If fetching it again times out, can't find the host, or gets a server error or a 401, 403, 408 or 429, the stored copy stands in for 5 minutes, however long the error page. A client ID AutoGPT hasn't seen before counts toward a [limit](../rate-limits.md#mcp-clients-identified-by-a-metadata-document) of 10 an hour for each user. The document's `client_id` must equal the URL, and `none` must be its `token_endpoint_auth_method` or one of its `token_endpoint_auth_methods_supported`. ChatGPT's document prefers `private_key_jwt`, which AutoGPT doesn't offer, and also lists `none`, so ChatGPT signs in as a public client. The document's `grant_types` must include `authorization_code`; any the token endpoint doesn't support, such as `urn:ietf:params:oauth:grant-type:jwt-bearer`, are ignored. Its `redirect_uris` follow the rules for a self-registered client, and so does a `client_name` that claims Claude, Anthropic, ChatGPT, OpenAI, Antigravity, AutoGPT or Otto, with the URL's host as the site that must back it. The client is public and gets only the MCP server's permissions. An app registered under the same URL comes first. The consent page shows the URL's host, marked Verified for a URL on a host in `OAUTH_VERIFIED_CLIENT_HOSTS` or listed exactly in `OAUTH_VERIFIED_CLIENT_IDS`. A self-hosted instance can turn this off with `OAUTH_CLIENT_ID_METADATA_DOCUMENTS=false`; such clients then can't sign in.

An `http` redirect URI on the loopback interface matches on any port (RFC 8252 §7.3), for every app, so a client can register `http://localhost/callback` and listen wherever it can. An `https` one matches only as registered. Every authorization response, a code or an error, carries `iss`, the issuer (RFC 9207), which the metadata states with `authorization_response_iss_parameter_supported`.

`OAUTH_BLOCKED_CLIENT_HOSTS`, a JSON list of hosts and desktop apps' link schemes (such as `com.example.app`; the server won't start with a URL or a port in it), cuts off any app, however it was registered, that sends users to one of those hosts or a subdomain, or to a link with one of those schemes. It also cuts off a client whose metadata document is on one of those hosts. An app an admin registered with such a URL as its client ID isn't identified by a document, so only its redirect URIs count. A registration for an app that's cut off is refused, the consent page won't open for it, and it gets no new tokens, so the access tokens it holds run out within the hour.

## OAuth Flow

The OAuth flow is technically the same whether you're using it for API access, SSO, or both. The main difference is which scopes you request.

### Step 1: Redirect User to Authorization

Redirect the user to the AutoGPT authorization page with the required parameters:

```url
https://platform.agpt.co/auth/authorize?
  client_id={YOUR_CLIENT_ID}&
  redirect_uri=https://yourapp.com/callback&
  scope=IDENTITY READ_LIBRARY RUN_AGENT READ_RUN&
  state={RANDOM_STATE_TOKEN}&
  code_challenge={PKCE_CHALLENGE}&
  code_challenge_method=S256&
  response_type=code
```

#### Parameters

| Parameter | Required | Description |
|-----------|----------|-------------|
| `client_id` | Yes | Your OAuth application's client ID |
| `redirect_uri` | Yes | URL to redirect after authorization (must match registered URI) |
| `scope` | Yes | Space-separated list of permissions (see [Permissions](authentication.md#permissions)). `offline_access` is accepted and ignored: every sign-in gets a refresh token |
| `state` | Yes | Random string to prevent CSRF attacks (store and verify on callback) |
| `code_challenge` | Yes | PKCE code challenge (see [PKCE](#pkce-implementation)) |
| `code_challenge_method` | Yes | Must be `S256` |
| `response_type` | Yes | Must be `code` |

### Step 2: Handle the Callback

After the user approves (or denies) access, they'll be redirected to your `redirect_uri`:

**Success:**

```url
https://yourapp.com/callback?code=AUTHORIZATION_CODE&state=RANDOM_STATE_TOKEN
```

**Error:**

```url
https://yourapp.com/callback?error=access_denied&error_description=User%20denied%20access&state=RANDOM_STATE_TOKEN
```

Always verify the `state` parameter matches what you sent in Step 1.

If the `client_id` is unknown or the `redirect_uri` is not one of your app's registered redirect URIs, the platform shows the user an error instead and sends them nowhere, so your app gets no callback.

### Step 3: Exchange Code for Tokens

Exchange the authorization code for access and refresh tokens. The token endpoint takes the request form-encoded (`application/x-www-form-urlencoded`), as OAuth 2.0 specifies, or as JSON. Send the client ID and secret in the body, as below, or as HTTP Basic credentials in an `Authorization` header, but not both:

```http
POST /api/oauth/token
Content-Type: application/json

{
  "grant_type": "authorization_code",
  "code": "{AUTHORIZATION_CODE}",
  "redirect_uri": "https://yourapp.com/callback",
  "client_id": "{YOUR_CLIENT_ID}",
  "client_secret": "{YOUR_CLIENT_SECRET}",
  "code_verifier": "{PKCE_VERIFIER}"
}
```

**Response:**

```json
{
  "token_type": "Bearer",
  "access_token": "agpt_xt_...",
  "access_token_expires_at": "2025-01-15T12:00:00Z",
  "expires_in": 3600,
  "refresh_token": "agpt_rt_...",
  "refresh_token_expires_at": "2025-02-14T12:00:00Z",
  "scope": "IDENTITY READ_LIBRARY RUN_AGENT READ_RUN",
  "scopes": ["IDENTITY", "READ_LIBRARY", "RUN_AGENT", "READ_RUN"]
}
```

`scope` and `scopes` hold the same permissions: `scope` space-separated, as OAuth 2.0 has it, and `scopes` as a list.

### Step 4: Use the Access Token

Include the access token in API requests:

```http
GET /api/v2/library/agents
Authorization: Bearer agpt_xt_...
```

**For SSO:** If you requested the `IDENTITY` scope, fetch user info to identify the user:

```http
GET /api/v2/me
Authorization: Bearer agpt_xt_...
```

**Response:**

```json
{
  "user_id": "user-uuid",
  "email": "john@example.com",
  "name": "John Doe",
  "timezone": "Europe/Amsterdam",
  "organization": { "id": "org-uuid", "name": "John's workspace", "is_personal": true },
  "team": null,
  "scopes": ["IDENTITY", "READ_LIBRARY", "RUN_AGENT", "READ_RUN"],
  "credential_type": "oauth"
}
```

`user_id` is stable, so use it to identify the user in your app.

See the [API reference](api-reference.md) for all available endpoints.

### Step 5: Refresh Tokens

Access tokens expire after 1 hour. Use the refresh token to get new tokens:

```http
POST /api/oauth/token
Content-Type: application/json

{
  "grant_type": "refresh_token",
  "refresh_token": "agpt_rt_...",
  "client_id": "{YOUR_CLIENT_ID}",
  "client_secret": "{YOUR_CLIENT_SECRET}"
}
```

**Response:**

```json
{
  "token_type": "Bearer",
  "access_token": "agpt_xt_...",
  "access_token_expires_at": "2025-01-15T13:00:00Z",
  "expires_in": 3600,
  "refresh_token": "agpt_rt_...",
  "refresh_token_expires_at": "2025-02-14T12:00:00Z",
  "scope": "IDENTITY READ_LIBRARY RUN_AGENT READ_RUN",
  "scopes": ["IDENTITY", "READ_LIBRARY", "RUN_AGENT", "READ_RUN"]
}
```

## Integration Setup Wizard

The Integration Setup Wizard guides users through connecting third-party services (like GitHub, Google, etc.) to their AutoGPT account. This is useful when your application needs users to have specific integrations configured.

### Redirect to the Wizard

```url
https://platform.agpt.co/auth/integrations/setup-wizard?
  client_id={YOUR_CLIENT_ID}&
  providers={BASE64_ENCODED_PROVIDERS}&
  redirect_uri=https://yourapp.com/callback&
  state={RANDOM_STATE_TOKEN}
```

#### Parameters

| Parameter | Required | Description |
|-----------|----------|-------------|
| `client_id` | Yes | Your OAuth application's client ID |
| `providers` | Yes | Base64-encoded JSON array of provider configurations |
| `redirect_uri` | Yes | URL to redirect after setup completes; must be one of your app's registered redirect URIs |
| `state` | Yes | Random string to prevent CSRF attacks |

#### Provider Configuration

The `providers` parameter is a Base64-encoded JSON array:

```javascript
const providers = [
  { provider: 'github', scopes: ['repo', 'read:user'] },
  { provider: 'google', scopes: ['https://www.googleapis.com/auth/calendar'] },
  { provider: 'slack' }  // Uses default scopes
];

const providersBase64 = btoa(JSON.stringify(providers));
```

### Handle the Callback

After setup completes:

**Success:**

```url
https://yourapp.com/callback?success=true&state=RANDOM_STATE_TOKEN
```

**Cancelled:**

```url
https://yourapp.com/callback?error=user_cancelled&error_description=User+cancelled+the+integration+setup&state=RANDOM_STATE_TOKEN
```

As with authorization, an unknown `client_id` or unregistered `redirect_uri` gets the user an error page and your app no callback.

## Provider Scopes Reference

When using the Integration Setup Wizard, you need to specify which scopes to request from each provider. Here are common providers and their scopes:

### GitHub

Documentation: https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps

| Scope | Description |
|-------|-------------|
| `repo` | Full control of private repositories |
| `read:user` | Read user profile data |
| `user:email` | Access user email addresses |
| `gist` | Create and manage gists |
| `workflow` | Update GitHub Actions workflows |

**Example:**

```javascript
{ provider: 'github', scopes: ['repo', 'read:user'] }
```

### Google

Documentation: https://developers.google.com/identity/protocols/oauth2/scopes

| Scope | Description |
|-------|-------------|
| `email` | View email address (default) |
| `profile` | View basic profile info (default) |
| `openid` | OpenID Connect (default) |
| `https://www.googleapis.com/auth/calendar` | Google Calendar access |
| `https://www.googleapis.com/auth/drive` | Google Drive access |
| `https://www.googleapis.com/auth/gmail.readonly` | Read Gmail messages |

**Example:**

```javascript
{ provider: 'google', scopes: ['https://www.googleapis.com/auth/calendar'] }
// Or use defaults (email, profile, openid):
{ provider: 'google' }
```

### Notion

Documentation: https://developers.notion.com/reference/capabilities

Notion uses a single OAuth scope that grants access based on pages the user selects during authorization.

### Linear

Documentation: https://developers.linear.app/docs/oauth/authentication

| Scope | Description |
|-------|-------------|
| `read` | Read access to Linear data |
| `write` | Write access to Linear data |
| `issues:create` | Create issues |

## PKCE Implementation

PKCE (Proof Key for Code Exchange) is required for all authorization requests. Here's how to implement it:

### JavaScript Example

```javascript
async function generatePkce() {
  // Generate a random code verifier
  const array = new Uint8Array(32);
  crypto.getRandomValues(array);
  const verifier = Array.from(array, b => b.toString(16).padStart(2, '0')).join('');

  // Create SHA-256 hash and base64url encode it
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier));
  const challenge = btoa(String.fromCharCode(...new Uint8Array(hash)))
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/, '');

  return { verifier, challenge };
}

// Usage:
const pkce = await generatePkce();
// Store pkce.verifier securely (e.g., in session storage)
// Use pkce.challenge in the authorization URL
```

### Python Example

```python
import hashlib
import base64
import secrets

def generate_pkce():
    # Generate a random code verifier
    verifier = secrets.token_urlsafe(32)

    # Create SHA-256 hash and base64url encode it
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).decode().rstrip('=')

    return verifier, challenge

# Usage:
verifier, challenge = generate_pkce()
# Store verifier securely in session
# Use challenge in the authorization URL
```

## Token Management

### Token Lifetimes

| Token Type | Lifetime |
|------------|----------|
| Access Token | 1 hour |
| Refresh Token | 30 days |
| Authorization Code | 10 minutes |

### Token Introspection

Check if a token is valid:

```http
POST /api/oauth/introspect
Content-Type: application/json

{
  "token": "agpt_xt_...",
  "token_type_hint": "access_token",
  "client_id": "{YOUR_CLIENT_ID}",
  "client_secret": "{YOUR_CLIENT_SECRET}"
}
```

**Response:**

```json
{
  "active": true,
  "scopes": ["IDENTITY", "READ_LIBRARY", "RUN_AGENT", "READ_RUN"],
  "client_id": "agpt_client_...",
  "user_id": "user-uuid",
  "exp": 1705320000,
  "token_type": "access_token"
}
```

### Token Revocation

Revoke a token when the user logs out:

```http
POST /api/oauth/revoke
Content-Type: application/json

{
  "token": "agpt_xt_...",
  "token_type_hint": "access_token",
  "client_id": "{YOUR_CLIENT_ID}",
  "client_secret": "{YOUR_CLIENT_SECRET}"
}
```

## Security Best Practices

1. **Store client secrets securely** - Never expose them in client-side code or version control
2. **Always use PKCE** - Required for all authorization requests
3. **Validate state parameters** - Prevents CSRF attacks
4. **Use HTTPS** - All production redirect URIs must use HTTPS
5. **Request minimal scopes** - Only request the permissions your app needs
6. **Handle token expiration** - Implement automatic token refresh
7. **Revoke tokens on logout** - Clean up when users disconnect your app

## Error Handling

### Common OAuth Errors

| Error | Description | Solution |
|-------|-------------|----------|
| `invalid_client` | Client ID not found or inactive | Verify client ID is correct |
| `invalid_redirect_uri` | Redirect URI not registered | Register URI with platform admin. The user sees an error and is not redirected, so no callback arrives |
| `invalid_scope` | Requested scope not allowed | Check allowed scopes for your app |
| `invalid_grant` | Code expired or already used, or a refresh token expired or revoked | Authorization codes are single-use. On a refused refresh, sign the user in again |
| `unauthorized_client` | The app isn't registered for that grant type, it registered itself and the instance has since turned registration off, or the instance has blocked a host it sends users to (`this application has been blocked`) | Use a grant the app was registered for. A self-registered client can't sign in again until registration is back on. For a blocked app, contact the instance's operator |
| `invalid_request` | The client authenticated both with HTTP Basic and in the body | Send the credentials one way |
| `access_denied` | User denied authorization | Handle gracefully in your UI |

The token endpoint answers a refused request with these codes as OAuth 2.0 specifies (RFC 6749 §5.2): a JSON body with `error` and `error_description`, plus `detail`, which repeats the description as the platform's other errors do. An `invalid_client` is a 401; if your app sent its credentials with HTTP Basic, the response also carries a `WWW-Authenticate: Basic` challenge.

### HTTP Status Codes

| Code | Meaning |
|------|---------|
| 200 | Success |
| 400 | Bad request (invalid parameters) |
| 401 | Unauthorized (invalid/expired token) |
| 403 | Forbidden (insufficient scope) |
| 404 | Resource not found |

## Support

For issues or questions about OAuth integration:

- Open an issue on [GitHub](https://github.com/Significant-Gravitas/AutoGPT)
- See the [AutoGPT Platform API](api-guide.md) guide for general API information
- Check the [API reference](api-reference.md) for endpoint details
