import { environment } from "@/services/environment";
import type {
  CurrentUserResult,
  RefreshSessionResult,
  SessionValidationResult,
} from "./server/session-checks";

// The auth store's session checks are plain requests to a route handler and
// must never be server actions: Next runs a tab's server actions one at a
// time, so a check the server never answers would hold up every later check
// and server action in that tab. Each request can be cancelled when it misses
// its deadline.

const SESSION_CHECK_PATH = "/api/auth/session";

// Every answer carries the revision of the build that gave it. One from
// another build means this tab was left open across a deploy.
export const REVISION_HEADER = "x-revision";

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
  // Before the status: a newer build that no longer knows this check answers
  // 404, and loading that build is what fixes it.
  if (isFromAnotherBuild(response)) throw new DeploymentSkewError();
  if (!response.ok) {
    throw new Error(`Session check ${check} answered ${response.status}`);
  }
  const answer: unknown = await response.json();
  if (!isAnswer(answer)) {
    throw new Error(`Session check ${check} got an answer it can't read`);
  }
  return answer;
}

// Only when both builds know their revision: a tab built without one can't
// tell another build from its own, so it takes the answer.
function isFromAnotherBuild(response: Response): boolean {
  const ours = environment.getRevision();
  const theirs = response.headers.get(REVISION_HEADER);
  return Boolean(ours && theirs && theirs !== ours);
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
