import { parseProviderFailure } from "./providerFailure";

/** Why the chat's continue route started no turn, read the same way
 *  wherever a task is picked back up: the paused card's Keep going, and
 *  "try again" on a stuck task in the chat and on Home. */
export type ContinueFailure =
  /** A turn already runs in the chat: it is the one to follow. */
  | { kind: "running" }
  /** The chat runs on a connection that can't pick a task up. */
  | { kind: "unsupported" }
  /** The account's own allowance is spent until `resetsAt`. */
  | { kind: "usage_limit"; resetsAt: string | null }
  /** A plan is needed first. */
  | { kind: "plan" }
  /** Too many chats run at once; the server's words say how many. */
  | { kind: "turn_cap"; message: string }
  | { kind: "failed" };

export function continueFailure(error: unknown): ContinueFailure {
  const failure = apiFailureOf(error);
  if (failure?.status === 409 && failure.detail === "unsupported_connection") {
    return { kind: "unsupported" };
  }
  // One turn per chat: the one already running is the one to follow.
  if (failure?.status === 409) return { kind: "running" };
  if (failure?.status === 402) return { kind: "plan" };
  if (failure?.status !== 429) return { kind: "failed" };
  const limit = parseProviderFailure(failure.detail);
  if (limit?.kind === "usage_limit") {
    return {
      kind: "usage_limit",
      resetsAt:
        limit.resetsAt !== null
          ? new Date(limit.resetsAt * 1000).toISOString()
          : null,
    };
  }
  // The running-turn cap explains itself.
  if (typeof failure.detail === "string" && failure.detail) {
    return { kind: "turn_cap", message: failure.detail };
  }
  return { kind: "failed" };
}

interface ApiFailure {
  status: number;
  detail: unknown;
}

/** The status and FastAPI `detail` of a call the generated client rejected. */
export function apiFailureOf(error: unknown): ApiFailure | null {
  if (!error || typeof error !== "object") return null;
  const { status, response } = error as {
    status?: unknown;
    response?: unknown;
  };
  if (typeof status !== "number") return null;
  const detail =
    response && typeof response === "object"
      ? (response as { detail?: unknown }).detail
      : undefined;
  return { status, detail };
}
