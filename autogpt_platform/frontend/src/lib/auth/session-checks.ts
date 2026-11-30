import { environment } from "@/services/environment";
import type {
  CurrentUserResult,
  RefreshSessionResult,
  SessionValidationResult,
} from "./server/session-checks";

// The auth store's session checks are plain requests to a route handler, not
// server actions. Next runs a tab's server actions one at a time, so a check
// the server never answered held up every later check and server action in
// that tab until a navigation cleared the queue (#17028). A request can also
// be cancelled when it misses its deadline.

const SESSION_CHECK_PATH = "/api/auth/session";

// Every answer carries the revision of the build that gave it. One from
// another build means this tab was left open across a deploy.
export const REVISION_HEADER = "x-revision";

type SessionCheckName = "current-user" | "validate" | "refresh";

export function getCurrentUser(signal: AbortSignal) {
  return ask<CurrentUserResult>("current-user", signal);
}

export function validateSession(path: string, signal: AbortSignal) {
  return ask<SessionValidationResult>("validate", signal, { path });
}

export function refreshSession(signal: AbortSignal) {
  return ask<RefreshSessionResult>("refresh", signal);
}

class DeploymentSkewError extends Error {
  constructor() {
    super("The server now runs another deployment");
    this.name = "DeploymentSkewError";
  }
}

export function isDeploymentSkew(error: unknown): boolean {
  return error instanceof Error && error.name === "DeploymentSkewError";
}

// POST keeps the page's path, which can hold a token, out of request URLs and
// logs, and out of any cache.
async function ask<T>(
  check: SessionCheckName,
  signal: AbortSignal,
  body: Record<string, unknown> = {},
): Promise<T> {
  const response = await fetch(`${SESSION_CHECK_PATH}/${check}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
    signal,
  });
  const revision = response.headers.get(REVISION_HEADER);
  if (revision && revision !== environment.getRevision()) {
    throw new DeploymentSkewError();
  }
  if (!response.ok) {
    throw new Error(`Session check ${check} answered ${response.status}`);
  }
  const answer: unknown = await response.json();
  if (!isAnswer(check, answer)) {
    throw new Error(`Session check ${check} got an answer it can't read`);
  }
  return answer as T;
}

// Only the auth backend's own answer may sign someone out, so anything else
// that comes back with a 200 (a proxy's page, an empty body) counts as no
// answer.
function isAnswer(check: SessionCheckName, answer: unknown): boolean {
  if (typeof answer !== "object" || answer === null || !("user" in answer)) {
    return false;
  }
  return (
    check !== "validate" ||
    typeof (answer as { isValid?: unknown }).isValid === "boolean"
  );
}
