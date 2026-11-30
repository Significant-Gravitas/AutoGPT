# Server-Side Session Validation with httpOnly Cookies

This implementation ensures that session validation is always performed on the server side using httpOnly cookies for improved security. Sessions are managed by Better Auth.

## Key Features

- **httpOnly Cookies**: Session cookies are inaccessible to client-side JavaScript, preventing XSS attacks
- **Server-Side Authentication**: All API requests are authenticated on the server using httpOnly cookies
- **Automatic Request Proxying**: All BackendAPI requests are automatically proxied through server actions
- **File Upload Support**: File uploads work seamlessly with httpOnly cookie authentication
- **Zero Code Changes**: Existing BackendAPI usage continues to work without modifications
- **Cross-Tab Logout**: Logout events are still synchronized across browser tabs

## How It Works

All API requests made through `BackendAPI` are automatically proxied through server actions that:

1. Retrieve the JWT token for the current Better Auth session from server-side httpOnly cookies
2. Make the authenticated request to the backend API
3. Return the response to the client

This includes both regular API calls and file uploads, all handled transparently!

## Usage

### Client Components

No changes needed! The existing `useAuth` hook and `useBackendAPI` continue to work:

```tsx
"use client";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";

function MyComponent() {
  const { user, isLoggedIn, isUserLoading, logOut } = useAuth();
  const api = useBackendAPI();

  if (isUserLoading) return <div>Loading...</div>;
  if (!isLoggedIn) return <div>Please log in</div>;

  // Regular API calls use secure server-side authentication
  const handleGetGraphs = async () => {
    const graphs = await api.listGraphs();
    console.log(graphs);
  };

  // File uploads also work with secure authentication
  const handleFileUpload = async (file: File) => {
    try {
      const mediaUrl = await api.uploadStoreSubmissionMedia(file);
      console.log("Uploaded:", mediaUrl);
    } catch (error) {
      console.error("Upload failed:", error);
    }
  };

  return (
    <div>
      <p>Welcome, {user?.email}!</p>
      <button onClick={handleGetGraphs}>Get Graphs</button>
      <input
        type="file"
        onChange={(e) =>
          e.target.files?.[0] && handleFileUpload(e.target.files[0])
        }
      />
      <button onClick={logOut}>Log Out</button>
    </div>
  );
}
```

### Server Components

Server components read the session directly:

```tsx
import { getServerUser } from "@/lib/auth/server/getServerUser";
import { redirect } from "next/navigation";

async function MyServerComponent() {
  const { user } = await getServerUser();

  if (!user) {
    redirect("/login");
  }

  return <div>Welcome, {user.email}!</div>;
}
```

### Server Actions

Server actions check the session the same way:

```tsx
"use server";
import { validateSession } from "@/lib/auth/server/session-checks";
import BackendAPI from "@/lib/autogpt-server-api";
import { redirect } from "next/navigation";

export async function myServerAction() {
  const { user, isValid } = await validateSession("/current-path");

  if (!isValid || !user) {
    redirect("/login");
    return;
  }

  // This automatically uses secure server-side authentication
  const api = new BackendAPI();
  const graphs = await api.listGraphs();

  return graphs;
}
```

### API Calls and File Uploads

All operations use the same simple code everywhere:

```tsx
// Works the same in both client and server contexts
const api = new BackendAPI();

// Regular API requests
const graphs = await api.listGraphs();
const user = await api.createUser();
const onboarding = await api.getUserOnboarding();

// File uploads
const file = new File(["content"], "example.txt", { type: "text/plain" });
const mediaUrl = await api.uploadStoreSubmissionMedia(file);
```

## Available Server Actions

- `getWebSocketToken()` - Mints a backend JWT for WebSocket authentication
- `serverLogout()` - Logs out the user server-side

A deploy can change the server's action IDs, and a tab left open then calls actions the server no longer knows ("Server Action not found"). The browser's callers of `serverLogout`, the login, sign-up and reset-password actions, the admin actions and the workflow import go through `callServerAction` (`lib/auth/deployment-reload.tsx`): on that error the page reloads once onto the build the server runs, behind a guard. The user asked for the action, so this reloads a tab they are looking at too. If a reload within the last minute didn't help, the user is asked to refresh instead. `/logout` signs out again once it has reloaded.

What the page does on its own hands off through `handOffToNewDeployment` instead: the live-updates connection when `getWebSocketToken` meets the same error, and a session check the server has no route for (below). A hidden tab reloads, behind the same guard; a tab the user is looking at is asked to refresh, since a reload could lose what they are typing. A page reloads at most once and asks at most once, whichever part of it notices the deploy first.

## The Client's Session Checks

The auth store checks the session with plain `POST` requests to `/api/auth/session/<check>` (`lib/auth/session-checks.ts`), answered by `lib/auth/server/session-checks.ts`:

- `current-user` - Gets the current user without path validation
- `validate` - Validates the current session and returns user data; the body carries the page's path, so it stays out of request URLs and logs
- `refresh` - Re-reads (and slides) the current cookie session

They must not be server actions. Next runs a tab's server actions one at a time, so a check the server took and never answered would hold up every later check and server action in that tab until a navigation. Each check stands alone: the client cancels one that gets no answer within 10 s, and the server stops waiting on the session lookup at the same 10 s and answers that it couldn't tell. The route isn't behind the authentication API's rate limits (see `docs/platform/rate-limits.md`).

The route and its answers are the same in every build, so an answer counts whichever build the server runs, and a deploy never reloads a tab through its session checks.

A sign-in or sign-up runs through the store's `runSignIn`. It cancels any check in flight, whose answer and cookies belong to the session from before, and starts none until the sign-in has answered. After a sign-up that creates a session, the store asks for it at once, so the next page starts from the new account.

## When a Session Check Signs the User Out

The client re-validates the session whenever the tab becomes visible again and when the browser comes back online (`useAuthStore`). Only a definite answer from Better Auth signs the user out: no session, or an expired, revoked or rejected (401) one. In that case `validateSession` returns `isValid: false` with a login redirect.

The backend also checks the session of every signed-in request whose token carries one (`sid`). A token without `sid`, signed before the claim was added, skips that check until `AUTH_LEGACY_TOKEN_DEADLINE` passes, so ending a session does not stop such a token before it expires. The backend's 401 `session_revoked` starts the same check a refocus does, so the user is signed out only when Better Auth confirms the session has ended; a 503 signs nobody out.

Every other failure leaves the user signed in:

- **Auth backend unreachable** (database down, or no answer from it within 10 s): the check answers `isUnavailable: true`.
- **Check request failed** (offline, aborted fetch, no answer within 10 s, a 5xx, or a reply that isn't the auth backend's answer): the client keeps the current user and retries with backoff (1 s doubling to 30 s, six attempts). The next focus or `online` event also retries.
- **The server has no such check** (a 404: it runs a build without the route, such as an older one after a rollback): the tab is handed to the build the server runs, the way the live-updates connection hands it off (a hidden tab reloads once, one in view is asked to refresh), without a warning on each attempt.

## Internal Architecture

### Request Flow

All API requests (including file uploads) follow this flow:

1. **Any API call**: `api.listGraphs()` or `api.uploadStoreSubmissionMedia(file)`
2. **Proxy server action**: `proxyApiRequest()` or `proxyFileUpload()` handles the request
3. **Server authentication**: Mints a backend JWT from the Better Auth session cookie (`better-auth.session_token`)
4. **Backend request**: Makes authenticated request to backend API
5. **Response**: Returns data to the calling code

### File Upload Implementation

File uploads are handled through a dedicated `proxyFileUpload` server action that:

- Receives the file data as FormData on the server
- Retrieves authentication tokens from httpOnly cookies
- Forwards the authenticated upload request to the backend
- Returns the upload result to the client

## Security Benefits

1. **XSS Protection**: httpOnly cookies can't be accessed by malicious scripts
2. **CSRF Protection**: Combined with SameSite cookie settings
3. **Server-Side Validation**: Session validation always happens on the trusted server
4. **Zero Token Exposure**: JWT tokens never exposed to client-side JavaScript
5. **Zero Attack Surface**: No client-side session manipulation possible
6. **Secure File Uploads**: File uploads maintain the same security model

## Migration Notes

- **No code changes required** - all existing BackendAPI usage continues to work
- File uploads now work seamlessly with httpOnly cookies
- Cross-tab logout functionality is preserved
- WebSocket connections may need reconnection after session changes
- All requests now have consistent security behavior
