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

export async function getCurrentUser(): Promise<CurrentUserResult> {
  try {
    const session = await getServerSession();
    return { user: session?.user ? mapSessionUser(session.user) : null };
  } catch (error) {
    console.error("Get current user error:", error);
    return {
      user: null,
      error: error instanceof Error ? error.message : "Unknown error",
    };
  }
}

export async function validateSession(
  currentPath: unknown,
): Promise<SessionValidationResult> {
  // The route is a public endpoint: the path is whatever the request sent.
  const path = typeof currentPath === "string" ? currentPath : "";
  if (typeof currentPath !== "string") {
    console.warn(
      "validateSession called without a valid currentPath:",
      currentPath,
    );
  }

  const invalid = {
    user: null,
    isValid: false,
    redirectPath: getRedirectPath(path) || undefined,
  };

  try {
    const session = await readServerSession();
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
    const session = await readServerSession();

    if (!session?.user) {
      return { user: null, error: "No active session" };
    }

    return { user: mapSessionUser(session.user) };
  } catch (error) {
    if (isSessionRejection(error)) {
      return { user: null, error: "No active session" };
    }

    console.error("Refresh session error:", error);
    return {
      user: null,
      error: error instanceof Error ? error.message : "Unknown error",
      isUnavailable: true,
    };
  }
}
