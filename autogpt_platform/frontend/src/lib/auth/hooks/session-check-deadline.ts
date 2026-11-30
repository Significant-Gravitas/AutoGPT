import * as Sentry from "@sentry/nextjs";

type SessionCheck = "getCurrentUser" | "validateSession" | "refreshSession";

// A session check that never answers must still end, or the store's
// one-check slot stays taken and the tab never checks its session again
// (#16988). The deadline is well above prod's observed p99, and a missed one
// counts as unavailable: the user stays signed in and the store retries.
//
// The request is cancelled when the deadline passes. Each check is a request
// of its own (lib/auth/session-checks.ts), so the next one goes straight out
// rather than waiting behind one that got no answer.
export const SESSION_CHECK_DEADLINE_MS = 10_000;

// The name of the deadline's timer function, `sessionCheckDeadline` below.
// The auth interleavings harness tells deadlines from the store's other
// timers by it.
export const SESSION_CHECK_DEADLINE_TIMER = "sessionCheckDeadline";

class SessionCheckTimeoutError extends Error {
  constructor(check: SessionCheck) {
    super(`${check} got no answer in time`);
    this.name = "SessionCheckTimeoutError";
  }
}

export function isSessionCheckTimeout(error: unknown): boolean {
  return error instanceof SessionCheckTimeoutError;
}

class SessionCheckCancelledError extends Error {
  constructor(check: SessionCheck) {
    super(`${check} was cancelled`);
    this.name = "SessionCheckCancelledError";
  }
}

export function isSessionCheckCancelled(error: unknown): boolean {
  return error instanceof SessionCheckCancelledError;
}

const checksInFlight = new Set<() => void>();

// Ends every session check in flight as cancelled and aborts its request, so
// the browser drops the response, its cookies included.
export function cancelSessionChecks(): void {
  for (const cancel of [...checksInFlight]) cancel();
}

export function withDeadline<T>(
  check: SessionCheck,
  send: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  const request = new AbortController();
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    function settle() {
      settled = true;
      clearTimeout(timer);
      checksInFlight.delete(cancel);
    }
    function end(reason: Error) {
      settle();
      reject(reason);
      request.abort();
    }
    function cancel() {
      end(new SessionCheckCancelledError(check));
    }
    function sessionCheckDeadline() {
      reportTimeout(check);
      end(new SessionCheckTimeoutError(check));
    }
    send(request.signal).then(
      (value) => {
        settle();
        resolve(value);
      },
      (error: unknown) => {
        settle();
        reject(error);
      },
    );
    checksInFlight.add(cancel);
    // Armed once the current turn ends: every page that mounts `useAuth` runs a
    // check, and code stepping timers in the same turn (fake-timer tests that
    // render the app) must not meet a deadline for an answer already on its way.
    queueMicrotask(() => {
      if (!settled) {
        timer = setTimeout(sessionCheckDeadline, SESSION_CHECK_DEADLINE_MS);
      }
    });
  });
}

// Sentry captures console warnings, so timeouts skip the console and are
// reported here: a breadcrumb each time, and a warning for the first of each
// kind per page load, since a server or network that doesn't answer times out
// again on every retry and refocus. The tag keeps the key it had when the
// checks were server actions, so the issue's history stays comparable.
const reportedTimeouts = new Set<SessionCheck>();

function reportTimeout(check: SessionCheck) {
  Sentry.addBreadcrumb({
    category: "session-check",
    level: "warning",
    message: `${check} got no answer in time`,
  });
  if (reportedTimeouts.has(check)) return;
  reportedTimeouts.add(check);
  Sentry.captureMessage("Session check got no answer in time", {
    level: "warning",
    tags: { context: "session-check", server_action: check },
  });
}
