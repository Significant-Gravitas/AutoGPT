import type {
  CurrentUserResult,
  RefreshSessionResult,
  SessionValidationResult,
} from "./server/session-checks";

// The auth store's session checks are plain requests to a route handler and
// must never be server actions: Next runs a tab's server actions one at a
// time, so a check the server never answers would hold up every later check
// and server action in that tab. Each request can be cancelled when it misses
// its deadline. The route's address and answers are the same in every build,
// so an answer counts whichever build the server runs.

const SESSION_CHECK_PATH = "/api/auth/session";

type SessionCheckName = "current-user" | "validate" | "refresh";

export function getCurrentUser(signal: AbortSignal) {
  return ask("current-user", signal, isCurrentUserAnswer);
}

export function validateSession(path: string, signal: AbortSignal) {
  return ask("validate", signal, isValidationAnswer, { path });
}

export function refreshSession(signal: AbortSignal) {
  return ask("refresh", signal, isRefreshAnswer);
}

class DeploymentSkewError extends Error {
  constructor() {
    super("The server runs a build without this session check");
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
  isAnswer: (answer: unknown) => answer is T,
  body: Record<string, unknown> = {},
): Promise<T> {
  const response = await fetch(`${SESSION_CHECK_PATH}/${check}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
    signal,
  });
  // A 404 means the server runs a build without this check, an older one
  // after a rollback: loading the build it runs is what fixes it.
  if (response.status === 404) throw new DeploymentSkewError();
  if (!response.ok) {
    throw new Error(`Session check ${check} answered ${response.status}`);
  }
  const answer: unknown = await response.json();
  if (!isAnswer(answer)) {
    throw new Error(`Session check ${check} got an answer it can't read`);
  }
  return answer;
}

// Only the auth backend's own answer may sign someone out, so anything else
// that comes back with a 200 (a proxy's page, an empty body) counts as no
// answer.
function isCurrentUserAnswer(answer: unknown): answer is CurrentUserResult {
  return typeof answer === "object" && answer !== null && "user" in answer;
}

function isRefreshAnswer(answer: unknown): answer is RefreshSessionResult {
  return isCurrentUserAnswer(answer);
}

function isValidationAnswer(
  answer: unknown,
): answer is SessionValidationResult {
  return (
    isCurrentUserAnswer(answer) &&
    "isValid" in answer &&
    typeof answer.isValid === "boolean"
  );
}
