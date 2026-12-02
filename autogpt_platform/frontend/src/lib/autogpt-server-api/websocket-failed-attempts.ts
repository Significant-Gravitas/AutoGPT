import { logWebSocketIssue, stripQuery } from "./websocket-logging";

// A failed attempt is a connection that closed before it lasted (see
// HEALTHY_AFTER_MS in websocket-connection.ts), signed in or not. The count
// starts over when a connection lasts, as the reconnect backoff does. The
// backoff starts at FIRST_RETRY_DELAY_MS and doubles after each failure up
// to MAX_RETRY_DELAY_MS, each wait jittered down by up to half: its doubling
// is the time it gives a drop that clears by itself (a deploy, a network
// change, a page too busy to sign in) to pass. By the sixth failure in a row
// it has finished doubling, and every retry from there waits the capped
// delay. Counted in attempts, not time: a hidden tab's timers and a sleeping
// laptop stretch the time between attempts, not their number.
export const FAILED_ATTEMPTS_REPORTED_AT = 6;

interface FailedAttempt {
  code: number;
  reason: string;
  signedIn: boolean;
}

/**
 * The failed attempts since the last connection that lasted.
 * logWebSocketClose logs each close as it happens, a 1013 below warn; a run
 * that reaches FAILED_ATTEMPTS_REPORTED_AT is also reported once, at error
 * level, so what keeps failing stays visible. Its title names the close
 * codes alone, so Sentry groups the reports by the kind of failure.
 */
export class FailedAttempts {
  private attempts: FailedAttempt[] = [];

  add(
    close: Pick<CloseEvent, "code" | "reason">,
    url: string,
    signedIn: boolean,
  ) {
    if (this.attempts.length >= FAILED_ATTEMPTS_REPORTED_AT) return;
    this.attempts.push({ code: close.code, reason: close.reason, signedIn });
    if (this.attempts.length < FAILED_ATTEMPTS_REPORTED_AT) return;
    const codes = this.attempts.map((attempt) => attempt.code);
    const reasons = this.attempts.map((attempt) => attempt.reason);
    const seen = [...new Set(codes)].sort((a, b) => a - b);
    logWebSocketIssue(
      "error",
      `[BackendAPI] WebSocket failed ${this.attempts.length} connection attempts in a row (close codes ${seen.join(", ")})`,
      {
        ws_close_codes: codes,
        ws_close_reasons: [...new Set(reasons.filter(Boolean))],
        ws_attempts_signed_in: this.attempts.filter(
          (attempt) => attempt.signedIn,
        ).length,
        ws_url: stripQuery(url),
      },
    );
  }

  /** A connection lasted, or the session ended: counting starts over. */
  clear() {
    this.attempts = [];
  }
}
