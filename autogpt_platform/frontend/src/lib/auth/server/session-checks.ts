import { getRedirectPath } from "../helpers";
import { mapSessionUser, type User } from "../types";
import {
  getServerSession,
  isSessionRejection,
  readServerSession,
} from "./getServerSession";

// The auth store's session checks, answered by /api/auth/session/[check].

export interface CurrentUserResult {
  user: User | null;
  error?: string;
}

export interface SessionValidationResult {
  user: User | null;
  isValid: boolean;
  redirectPath?: string;
  // The auth backend couldn't be reached, so the session's state is unknown.
  // Callers must keep the user signed in and retry rather than log them out.
  isUnavailable?: boolean;
}

export interface RefreshSessionResult {
  user: User | null;
  error?: string;
  isUnavailable?: boolean;
}

// What a check answers when the lookup fails: the client only needs to know
// it did, and the detail is logged here.
const LOOKUP_FAILED = "Session lookup failed";

// The client's deadline (hooks/session-check-deadline.ts). By then the browser
// has cancelled the request, so the handler stops waiting too. The database
// still finishes the query; the auth pool's size and its connection wait cap
// how many such lookups can pile up.
export const SESSION_LOOKUP_TIMEOUT_MS = 10_000;

class SessionLookupTimeoutError extends Error {
  constructor() {
    super(`The session lookup took over ${SESSION_LOOKUP_TIMEOUT_MS} ms`);
    this.name = "SessionLookupTimeoutError";
  }
}

export async function getCurrentUser(): Promise<CurrentUserResult> {
  try {
    const session = await withinLookupTime(getServerSession());
    return { user: session?.user ? mapSessionUser(session.user) : null };
  } catch (error) {
    console.error("Get current user error:", error);
    return { user: null, error: LOOKUP_FAILED };
  }
}

export async function validateSession(
  currentPath: unknown,
): Promise<SessionValidationResult> {
  // The route is a public endpoint: the path is whatever the request sent, so
  // only its type is logged.
  const path = typeof currentPath === "string" ? currentPath : "";
  if (typeof currentPath !== "string") {
    console.warn(
      "validateSession called without a valid currentPath:",
      typeof currentPath,
    );
  }

  const invalid = {
    user: null,
    isValid: false,
    redirectPath: getRedirectPath(path) || undefined,
  };

  try {
    const session = await withinLookupTime(readServerSession());
    if (!session?.user) return invalid;

    return {
      user: mapSessionUser(session.user),
      isValid: true,
    };
  } catch (error) {
    if (isSessionRejection(error)) return invalid;

    console.error("Session validation error:", error);
    return { user: null, isValid: false, isUnavailable: true };
  }
}

export async function refreshSession(): Promise<RefreshSessionResult> {
  try {
    // Cookie sessions don't need an explicit token refresh; re-reading
    // the session is enough to confirm (and slide) it.
    const session = await withinLookupTime(readServerSession());

    if (!session?.user) {
      return { user: null, error: "No active session" };
    }

    return { user: mapSessionUser(session.user) };
  } catch (error) {
    if (isSessionRejection(error)) {
      return { user: null, error: "No active session" };
    }

    console.error("Refresh session error:", error);
    return { user: null, error: LOOKUP_FAILED, isUnavailable: true };
  }
}

function withinLookupTime<T>(lookup: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(
      () => reject(new SessionLookupTimeoutError()),
      SESSION_LOOKUP_TIMEOUT_MS,
    );
  });
  return Promise.race([lookup, timeout]).finally(() => clearTimeout(timer));
}
