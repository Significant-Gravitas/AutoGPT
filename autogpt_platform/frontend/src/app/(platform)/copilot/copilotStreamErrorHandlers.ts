import { toast } from "@/components/molecules/Toast/use-toast";

import {
  describeProviderFailure,
  parseProviderFailure,
  type ProviderFailure,
} from "./providerFailure";

/**
 * Parses a backend-encoded error code from an `errorText` payload.
 *
 * The AI-SDK SSE protocol enforces `z.strictObject({type, errorText})`
 * on StreamError frames, so the backend cannot attach a top-level `code`
 * field. Instead it prefixes the message with `[code:<id>] <msg>` and
 * this helper extracts it client-side.
 */
export function parseBackendErrorCode(raw: string): {
  code: string | null;
  message: string;
} {
  const match = raw.match(/^\s*\[code:([a-z0-9_]+)\]\s*(.*)$/is);
  if (!match) return { code: null, message: raw };
  return { code: match[1], message: match[2].trim() };
}

/**
 * User-facing toast copy for each backend error code we surface.
 * `description` defaults to the backend's error message when provided;
 * `fallbackDescription` is used when the backend sends only the code.
 */
const TOAST_BY_BACKEND_CODE: Record<
  string,
  { title: string; fallbackDescription: string }
> = {
  idle_timeout: {
    title: "Your expert stopped responding",
    fallbackDescription:
      "A tool call got stuck and the session timed out. Press Try Again to resume.",
  },
  tool_stalled: {
    title: "A tool call is taking too long",
    fallbackDescription:
      "The assistant is waiting on a tool that hasn't responded. Press Try Again to restart.",
  },
  transient_api_error: {
    title: "Connection hiccup",
    fallbackDescription:
      "We hit a temporary error talking to the model. Press Try Again to continue.",
  },
  circuit_breaker_empty_tool_calls: {
    title: "Your expert paused",
    fallbackDescription:
      "The assistant made too many empty tool calls in a row and was paused. Press Try Again to continue.",
  },
  all_attempts_exhausted: {
    title: "Conversation too long",
    fallbackDescription:
      "We couldn't fit this chat's history into the model after several attempts. Start a new chat or clear some history.",
  },
  sdk_stream_error: {
    title: "Your expert ran into an error",
    fallbackDescription:
      "Something went wrong while the assistant was responding. Press Try Again to retry.",
  },
  sdk_error: {
    title: "Your expert ran into an error",
    fallbackDescription:
      "The assistant couldn't complete this turn. Press Try Again to retry.",
  },
  provider_unavailable: {
    title: "Your expert is temporarily unavailable",
    fallbackDescription:
      "The AI model provider is temporarily unavailable. We've been alerted and are working on it. Please try again shortly.",
  },
  sandbox_limit_reached: {
    title: "Couldn't start a sandbox",
    fallbackDescription:
      "Wait for one of your tasks to finish, then try again.",
  },
  local_pc_folder_changed: {
    title: "This chat's folder has changed",
    fallbackDescription:
      "The folder this chat uses on your computer was moved or replaced, or can't be reached. Start a new chat and pick the folder again.",
  },
  local_pc_executor_unavailable: {
    title: "Your computer isn't connected",
    fallbackDescription:
      "Your Local PC executor isn't connected. Start it on your computer, then try again.",
  },
  local_pc_off_in_organization: {
    title: "This chat can't reach your computer",
    fallbackDescription:
      "This organization doesn't allow members' own computers. An owner or admin can change that in the organization's settings.",
  },
  local_pc_organization_unchecked: {
    title: "Couldn't check your organization's settings",
    fallbackDescription:
      "Whether this organization allows members' own computers could not be checked just now. Try again.",
  },
  max_budget_exhausted: {
    title: "Turn budget reached",
    fallbackDescription:
      "This turn reached its spending limit. Send a follow-up to continue with a smaller scope. If your account usage limit is also reached, wait for it to reset.",
  },
};

/** Fallback toast shown for any `[code:X]` we don't have specific copy for. */
const GENERIC_BACKEND_TOAST = {
  title: "Your expert ran into a problem",
  fallbackDescription:
    "The assistant stopped unexpectedly. Press Try Again to retry.",
};

/** With tasks on, a limit on running work is a limit on tasks: its server
 *  message names sandboxes and how many may run, so the toast says its own. */
const TASKS_ON_TOAST_BY_BACKEND_CODE: Record<
  string,
  { title: string; fallbackDescription: string; ownDescription: true }
> = {
  sandbox_limit_reached: {
    title: "Too many tasks are running",
    fallbackDescription:
      "Wait for one of your tasks to finish, then try again.",
    ownDescription: true,
  },
};

/** With tasks on, the same code refused by the platform's own limit, or
 *  because the count could not be read: the person's tasks are not why, so
 *  waiting for one of them would not help. */
const TASKS_ON_BUSY_TOAST = {
  title: "Couldn't start this right now",
  fallbackDescription: "Please try again in a few minutes.",
  ownDescription: true,
} as const;

// The account's own cap, as `backend/util/sandbox_limits.py` words it. A
// refusal worded otherwise gets the busy toast, which is true for every one.
const ACCOUNT_CAP_WORDS = /on your account/i;

export function backendToastCopy(
  code: string,
  tasksOn: boolean,
  serverMessage?: string,
): { title: string; fallbackDescription: string; ownDescription?: true } {
  if (
    tasksOn &&
    code === "sandbox_limit_reached" &&
    serverMessage &&
    !ACCOUNT_CAP_WORDS.test(serverMessage)
  )
    return TASKS_ON_BUSY_TOAST;
  return (
    (tasksOn ? TASKS_ON_TOAST_BY_BACKEND_CODE[code] : undefined) ??
    TOAST_BY_BACKEND_CODE[code] ??
    GENERIC_BACKEND_TOAST
  );
}

/**
 * Extract the human-readable error detail. FastAPI typically wraps 4xx
 * responses in `{"detail": "..."}` — if the SDK surfaced that as JSON in
 * `error.message`, unwrap to the nested string; otherwise use the raw message.
 */
function extractErrorDetail(error: Error): string {
  try {
    const parsed = JSON.parse(error.message) as unknown;
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      "detail" in parsed &&
      typeof (parsed as { detail: unknown }).detail === "string"
    ) {
      return (parsed as { detail: string }).detail;
    }
  } catch {
    // Not JSON — use message as-is
  }
  return error.message;
}

/**
 * A typed provider-failure envelope, when FastAPI's `{"detail": ...}` wraps
 * an object instead of a string (e.g. the 429 raised for the platform usage
 * cap). `extractErrorDetail` above only unwraps string details, so a
 * structured refusal used to fall through to substring guessing and never
 * reached the "switch connection" UI. Checked separately so the string path
 * stays untouched for every other error shape.
 */
function extractProviderFailureDetail(error: Error): ProviderFailure | null {
  try {
    const parsed = JSON.parse(error.message) as unknown;
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      "detail" in parsed &&
      typeof (parsed as { detail: unknown }).detail === "object" &&
      (parsed as { detail: unknown }).detail !== null
    ) {
      return parseProviderFailure((parsed as { detail: unknown }).detail);
    }
  } catch {
    // Not JSON
  }
  return null;
}

/**
 * Where a usage limit was refused. The two limits do not share an answer:
 *
 * - `"admission"`: the backend refused the turn before the stream opened,
 *   which only our own budget does. The envelope came in the HTTP error body.
 * - `"provider"`: the connection the turn ran on refused it mid-turn. The
 *   envelope rode the live stream.
 *
 * Told apart by origin rather than by `authProvider` because a self-host
 * runs its own OpenRouter or local gateway on the "platform" route, so its
 * upstream 429 carries the same `authProvider` as our admission cap.
 */
export type UsageLimitOrigin = "admission" | "provider";

interface HandleStreamErrorArgs {
  error: Error;
  onRateLimit: (
    message: string,
    providerFailure?: ProviderFailure,
    origin?: UsageLimitOrigin,
  ) => void;
  onReconnect: () => void;
  /**
   * The account has no plan (HTTP 402). The backend refuses before saving the
   * prompt, so the caller puts it back in the composer; the chat's error
   * banner is the one message and carries the upgrade path, so no toast.
   */
  onPaywall?: () => void;
  /**
   * The send was refused because another reply holds the chat (HTTP 409),
   * as when Otto is still answering someone else in a multiplayer chat. The
   * message was not saved, so the caller puts it back in the composer, and
   * the server's reason is toasted. Without it a 409 falls through as before.
   */
  onConflict?: () => void;
  isUserStoppingRef: React.MutableRefObject<boolean>;
  /** Tasks are on for the account: a few toasts name the outcome instead. */
  tasksOn?: boolean;
  /**
   * The typed envelope, when this turn sent one. It is the only source here
   * that actually knows what happened; every branch below it is inference
   * from error text.
   */
  providerFailure?: ProviderFailure | null;
}

/**
 * Process a stream error from `useChat.onError`. Surfaces the right toast
 * (or rate-limit UI), and decides whether to retry via reconnect.
 *
 * Dispatch order (exclusive branches):
 *  -. HTTP 402 (no plan) → `onPaywall`; the error banner says the rest.
 *  -. HTTP 409 (send refused while another reply runs) → the server's
 *     reason as a toast, then `onConflict`, when the caller passes one.
 *  0. A typed provider-failure envelope → its own copy.
 *  1. `[code:<id>]` backend prefix → curated or generic backend toast.
 *  2. Legacy `usage limit` substring → rate-limit UI via `onRateLimit`.
 *  3. Legacy 401 / auth failure → auth-error toast.
 *  4. TypeError / AbortError / "connection interrupted" → reconnect.
 *  5. Anything else silently falls through (the AI-SDK also surfaces
 *     `error` into the hook's `error` return, which drives the inline
 *     error banner).
 */
export function handleStreamError({
  error,
  onRateLimit,
  onReconnect,
  onPaywall,
  onConflict,
  isUserStoppingRef,
  tasksOn = false,
  providerFailure: streamedProviderFailure,
}: HandleStreamErrorArgs): void {
  const status = (error as { status?: unknown }).status;
  if (status === 402) {
    onPaywall?.();
    return;
  }
  const errorDetail = extractErrorDetail(error);
  if (status === 409 && onConflict) {
    toast({
      title: "Message not sent",
      description: errorDetail,
      variant: "destructive",
    });
    onConflict();
    return;
  }
  // The live stream's typed envelope wins when present; otherwise recover
  // one from a structured 429/etc. body raised before streaming started.
  const providerFailure =
    streamedProviderFailure ?? extractProviderFailureDetail(error);

  // 0. The server said what went wrong, so stop guessing.
  if (providerFailure) {
    const copy = describeProviderFailure(providerFailure);
    if (providerFailure.kind === "usage_limit") {
      // Still routed through the rate-limit path: it restores the composer
      // text for a message the backend refused before persisting, which a
      // toast alone would lose.
      //
      // The failure travels with it, and so does where it was refused, so
      // the caller can tell the two limits apart. They are not the same
      // event: our own credits running out is answered by upgrading a plan
      // with us, and a linked subscription running out is answered by
      // continuing on a different connection. Offering the first for the
      // second asks someone to pay us because OpenAI said no.
      const origin: UsageLimitOrigin = streamedProviderFailure
        ? "provider"
        : "admission";
      onRateLimit(
        `${copy.title}. ${copy.description}`,
        providerFailure,
        origin,
      );
      return;
    }
    toast({
      title: copy.title,
      description: copy.description,
      variant: "destructive",
    });
    return;
  }

  // 1. Coded backend errors take precedence over message-text heuristics.
  const { code: backendCode, message: backendMessage } =
    parseBackendErrorCode(errorDetail);
  if (backendCode) {
    const userToast = backendToastCopy(backendCode, tasksOn, backendMessage);
    toast({
      title: userToast.title,
      description:
        (!userToast.ownDescription && backendMessage) ||
        userToast.fallbackDescription,
      variant: "destructive",
    });
    return;
  }

  // 2. Rate limit (FastAPI 429 body contains "usage limit")
  if (errorDetail.toLowerCase().includes("usage limit")) {
    onRateLimit(
      errorDetail || "You've reached your usage limit. Please try again later.",
    );
    return;
  }

  // 3. Authentication failures (from getCopilotAuthHeaders or 401 responses).
  // It is the error's text that is read, not a response's status: "401"
  // counts only as a whole word in it, never inside a longer one such as an
  // id.
  const isAuthError =
    errorDetail.includes("Authentication failed") ||
    errorDetail.includes("Unauthorized") ||
    errorDetail.includes("Not authenticated") ||
    /\b401\b/.test(errorDetail);
  if (isAuthError) {
    toast({
      title: "Authentication error",
      description: "Your session may have expired. Please sign in again.",
      variant: "destructive",
    });
    return;
  }

  // 4. Transient network / abort — reconnect so the "Try Again" affordance
  // (persisted retryable-error marker on the session) lights up.
  if (isUserStoppingRef.current) return;
  const isNetworkError =
    error.name === "TypeError" || error.name === "AbortError";
  const isTransientApiError = errorDetail.includes("connection interrupted");
  if (isNetworkError || isTransientApiError) {
    onReconnect();
  }
}
