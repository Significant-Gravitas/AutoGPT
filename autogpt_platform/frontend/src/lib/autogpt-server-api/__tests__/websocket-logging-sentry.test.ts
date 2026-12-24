import * as Sentry from "@sentry/nextjs";
import {
  afterAll,
  afterEach,
  beforeAll,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import {
  FAILED_ATTEMPTS_REPORTED_AT,
  FailedAttempts,
} from "../websocket-failed-attempts";
import {
  describeCloseEvent,
  logWebSocketClose,
  logWebSocketIssue,
} from "../websocket-logging";

// Pins the actual mechanism the fix relies on: the Sentry event is created by
// captureConsoleIntegration from our console call, so it has to pick up both
// the summary (as its title) and the scope extras set around that call.
const events: Sentry.ErrorEvent[] = [];

beforeAll(() => {
  // Spy before init so the console patch wraps the spy: Sentry's integration
  // only sees calls made through the console it patched.
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  vi.spyOn(console, "debug").mockImplementation(() => undefined);
  Sentry.init({
    dsn: "https://examplePublicKey@o0.ingest.sentry.io/0",
    integrations: [
      Sentry.captureConsoleIntegration({ levels: ["error", "warn"] }),
    ],
    // A flush would post a report of the events beforeSend dropped, and MSW
    // logs that unhandled request as a console.error: an event of its own.
    sendClientReports: false,
    beforeSend(event) {
      events.push(event);
      return null;
    },
  });
});

afterEach(() => {
  events.length = 0;
});

afterAll(() => {
  vi.restoreAllMocks();
});

describe("websocket logging reaching Sentry", () => {
  it("sends the close code and reason as the event title, with extras", async () => {
    const { summary, extra } = describeCloseEvent(
      { code: 4002, reason: "Invalid token", wasClean: true },
      "wss://ws.example.com/ws?token=secret-token",
      "connecting",
    );

    logWebSocketIssue(
      "error",
      `[BackendAPI] WebSocket failed to connect: ${summary}`,
      extra,
    );
    await Sentry.flush(2000);

    expect(events).toHaveLength(1);
    const event = events[0];
    expect(event.message).toBe(
      '[BackendAPI] WebSocket failed to connect: code 4002 (invalid token), reason "Invalid token", wasClean true',
    );
    expect(event.extra).toMatchObject({
      ws_close_code: 4002,
      ws_close_code_name: "invalid token",
      ws_close_reason: "Invalid token",
      ws_was_clean: true,
      ws_phase: "connecting",
      ws_url: "wss://ws.example.com/ws",
    });
    expect(JSON.stringify(event)).not.toContain("secret-token");
  });

  it("sends nothing for a 1013 close, which the client retries", async () => {
    const tryAgainLater = {
      code: 1013,
      reason: "Try again later",
      wasClean: true,
    } as CloseEvent;

    logWebSocketClose(tryAgainLater, "wss://ws.example.com/ws", false, false);
    logWebSocketClose(tryAgainLater, "wss://ws.example.com/ws", true, false);
    await Sentry.flush(2000);

    expect(events).toHaveLength(0);
  });

  it("sends one error for attempts that keep failing, titled by their close codes alone", async () => {
    const attempts = new FailedAttempts();
    const closes = [
      { code: 1013, reason: "Try again later", signedIn: false },
      { code: 1006, reason: "", signedIn: false },
      { code: 1013, reason: "Try again", signedIn: true },
      { code: 1013, reason: "Try again later", signedIn: false },
      { code: 1013, reason: "Session token requires renewal", signedIn: false },
      { code: 1013, reason: "Try again", signedIn: true },
      // Past the report: not in it.
      { code: 1011, reason: "Event stream interrupted", signedIn: false },
    ];

    for (const { code, reason, signedIn } of closes) {
      attempts.add(
        { code, reason },
        "wss://ws.example.com/ws?token=secret-token",
        signedIn,
      );
    }
    await Sentry.flush(2000);

    expect(events).toHaveLength(1);
    expect(events[0].level).toBe("error");
    expect(events[0].message).toBe(
      `[BackendAPI] WebSocket failed ${FAILED_ATTEMPTS_REPORTED_AT} connection attempts in a row (close codes 1006, 1013)`,
    );
    expect(events[0].extra).toMatchObject({
      ws_close_codes: [1013, 1006, 1013, 1013, 1013, 1013],
      ws_close_reasons: [
        "Try again later",
        "Try again",
        "Session token requires renewal",
      ],
      ws_attempts_signed_in: 2,
      ws_url: "wss://ws.example.com/ws",
    });
    expect(JSON.stringify(events[0])).not.toContain("secret-token");
  });
});
