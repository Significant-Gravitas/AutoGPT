import { logWebSocketIssue, stripQuery } from "./websocket-logging";

// The reconnect backoff (websocket-connection.ts) waits 1, 2, 4, 8 and 16 s
// (each jittered down by up to half) after the first five failures: the time
// it gives a drop that clears by itself (a deploy, a network change, a page
// too busy to sign in) to pass. The sixth failure in a row comes after all of
// those, at least 15.5 s of waiting in unless the page coming back into view
// retried early, and every retry after it waits the capped 15 to 30 s.
// Counted in attempts, not time: a hidden tab's timers and a sleeping laptop
// stretch the time between attempts, not their number.
export const FAILED_ATTEMPTS_REPORTED_AT = 6;

/**
 * The attempts closed before they signed in, since the last one that did.
 * logWebSocketClose logs each close as it happens, a 1013 below warn; a run
 * that reaches FAILED_ATTEMPTS_REPORTED_AT is also reported once, at error
 * level, with the close codes it saw, so what keeps failing stays visible.
 */
export class FailedAttempts {
  private codes: number[] = [];

  add(code: number, url: string) {
    if (this.codes.length >= FAILED_ATTEMPTS_REPORTED_AT) return;
    this.codes.push(code);
    if (this.codes.length < FAILED_ATTEMPTS_REPORTED_AT) return;
    const seen = [...new Set(this.codes)].sort((a, b) => a - b);
    logWebSocketIssue(
      "error",
      `[BackendAPI] WebSocket failed to connect ${this.codes.length} times in a row (close codes ${seen.join(", ")})`,
      { ws_close_codes: [...this.codes], ws_url: stripQuery(url) },
    );
  }

  /** An attempt signed in, or the session ended: counting starts over. */
  clear() {
    this.codes = [];
  }
}
