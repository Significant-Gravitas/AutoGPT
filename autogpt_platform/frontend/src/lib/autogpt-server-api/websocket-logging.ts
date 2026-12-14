import * as Sentry from "@sentry/nextjs";

/**
 * `captureConsoleIntegration` (see `instrumentation-client.ts`) turns every
 * console.error/warn into a Sentry event whose title is the console arguments
 * `String()`-ed and joined with a space, so any object argument becomes
 * "[object …]". These helpers flatten WebSocket events into a readable summary,
 * which is logged as the only console argument, plus structured Sentry extras.
 */

// RFC 6455 status codes, plus the 4xxx codes the backend sends itself
// (see autogpt_platform/backend/backend/api/ws_api.py).
const CLOSE_CODE_NAMES: Record<number, string> = {
  1000: "normal closure",
  1001: "going away",
  1002: "protocol error",
  1003: "unsupported data",
  1005: "no status received",
  1006: "abnormal closure",
  1007: "invalid frame payload data",
  1008: "policy violation",
  1009: "message too big",
  1010: "mandatory extension missing",
  1011: "internal server error",
  1012: "service restart",
  1013: "try again later",
  1014: "bad gateway",
  1015: "TLS handshake failure",
  4001: "missing authentication token",
  4002: "invalid token",
  4003: "invalid token",
  4004: "account banned",
};

const READY_STATE_NAMES: Record<number, string> = {
  0: "CONNECTING",
  1: "OPEN",
  2: "CLOSING",
  3: "CLOSED",
};

export type WebSocketEventDetails = {
  /** Goes into the log line, and so into the Sentry issue title. */
  summary: string;
  /** Goes into the Sentry event's extras. */
  extra: Record<string, unknown>;
};

export function describeCloseEvent(
  event: Pick<CloseEvent, "code" | "reason" | "wasClean">,
  url: string,
  phase: "connecting" | "connected",
): WebSocketEventDetails {
  const name = CLOSE_CODE_NAMES[event.code] ?? "unknown code";
  const reason = event.reason || "(none)";
  return {
    summary: `code ${event.code} (${name}), reason "${reason}", wasClean ${Boolean(
      event.wasClean,
    )}`,
    extra: {
      ws_close_code: event.code,
      ws_close_code_name: name,
      ws_close_reason: event.reason || "",
      ws_was_clean: Boolean(event.wasClean),
      ws_phase: phase,
      ws_url: stripQuery(url),
    },
  };
}

export function describeErrorEvent(
  event: Pick<Event, "type"> & { target?: unknown },
  url: string,
): WebSocketEventDetails {
  // The spec deliberately gives error events no detail, so the socket's own
  // state is all there is to report beyond the event type.
  const target = event.target as { readyState?: number; url?: string } | null;
  const readyState = target?.readyState;
  const readyStateName =
    readyState !== undefined
      ? (READY_STATE_NAMES[readyState] ?? "unknown")
      : "unknown";
  const targetUrl = stripQuery(target?.url ?? url);
  return {
    summary: `type "${event.type || "error"}", readyState ${readyStateName}, url ${targetUrl}`,
    extra: {
      ws_event_type: event.type || "error",
      ws_ready_state: readyState ?? null,
      ws_ready_state_name: readyStateName,
      ws_url: targetUrl,
    },
  };
}

/**
 * Logs `message` and attaches `extra` to the Sentry event that
 * `captureConsoleIntegration` creates from that same console call: the
 * integration captures on a fork of the scope that is current while console
 * runs, so extras set here are inherited by the event.
 */
export function logWebSocketIssue(
  level: "error" | "warn",
  message: string,
  extra: Record<string, unknown>,
): void {
  Sentry.withScope((scope) => {
    scope.setExtras(extra);
    console[level](message);
  });
}

/** Keeps the auth token out of anything we report. */
export function stripQuery(url: string): string {
  const queryStart = url.indexOf("?");
  return queryStart === -1 ? url : url.slice(0, queryStart);
}

export function isAuthenticationClose(code: number): boolean {
  return [4002, 4003, 4004].includes(code);
}

// This client always sends its token, so a 4001 comes from a backend that
// still expects it in the URL. Each one is retried and logged at info; a run
// of them is reported once, as any run of failed attempts is
// (websocket-failed-attempts.ts).
export function isTokenInURLClose(code: number): boolean {
  return code === 4001;
}

// The server asking the client to come back (backend/api/ws_api.py,
// conn_manager.py): the sign-in message came late, the session token needs
// renewing, the auth service is unavailable, the user already holds as many
// sockets as one server takes or a shard has no room for their streams, the
// room went between admitting the socket and opening its stream, or an open
// connection's account check timed out. Logged at debug, since the client
// reconnects; a run of failed attempts is reported once
// (websocket-failed-attempts.ts).
export function isTryAgainLaterClose(code: number): boolean {
  return code === 1013;
}

export function logWebSocketClose(
  event: CloseEvent,
  url: string,
  connected: boolean,
  intentional: boolean,
): void {
  const { summary, extra } = describeCloseEvent(
    event,
    url,
    connected ? "connected" : "connecting",
  );
  if (intentional) {
    console.debug(`[BackendAPI] WebSocket closed on purpose: ${summary}`);
  } else if (isAuthenticationClose(event.code)) {
    console.info(`[BackendAPI] WebSocket authentication rejected: ${summary}`);
  } else if (isTokenInURLClose(event.code)) {
    console.info(
      `[BackendAPI] WebSocket sign-in not read; retrying: ${summary}`,
    );
  } else if (isTryAgainLaterClose(event.code)) {
    console.debug(
      `[BackendAPI] WebSocket asked to try again later; reconnecting: ${summary}`,
    );
  } else {
    logWebSocketIssue(
      connected ? "warn" : "error",
      `[BackendAPI] WebSocket ${connected ? "connection closed" : "failed to connect"}: ${summary}`,
      extra,
    );
  }
}
