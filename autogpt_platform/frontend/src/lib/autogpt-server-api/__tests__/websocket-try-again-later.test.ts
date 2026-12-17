import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/actions", () => ({ getWebSocketToken: vi.fn() }));

import { getWebSocketToken } from "@/lib/auth/actions";
import BackendAPI from "../client";
import { FakeWebSocket } from "./websocket-fake";

// The server closes a socket with 1013, "Try again later", to make the client
// come back: a sign-in message that came late, no room for the socket, an
// account check that timed out (websocket-logging.ts lists every case). The
// client reconnects, so a 1013 stays below warn: Sentry turns every
// console.error and console.warn into an event, and the journeys fail any
// page that logs a console.error. Attempts that keep failing are reported
// once (websocket-failed-attempts.test.ts).
describe("BackendAPI WebSocket closed with 1013", () => {
  let api: BackendAPI;
  let logs: ReturnType<typeof spyOnConsole>;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("WebSocket", FakeWebSocket);
    FakeWebSocket.instances = [];
    vi.mocked(getWebSocketToken)
      .mockReset()
      .mockResolvedValue({ token: "test-token" });
    // The low end of each jittered retry window: half the backoff step.
    vi.spyOn(Math, "random").mockReturnValue(0);
    logs = spyOnConsole();
    api = new BackendAPI("http://test", "ws://test/ws");
  });
  afterEach(() => {
    api.disconnectWebSocket();
    vi.clearAllTimers();
    vi.unstubAllGlobals();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  async function socketAt(index: number) {
    await vi.waitFor(
      () => expect(FakeWebSocket.instances.length).toBeGreaterThan(index),
      { interval: 1 },
    );
    return FakeWebSocket.instances[index];
  }

  it("reconnects after a 1013 while connecting, logging it at debug only", async () => {
    const connected = vi.fn();
    api.onWebSocketConnect(connected);
    const first = await socketAt(0);
    first.open();
    first.serverClose(1013, "Try again later");

    expect(logs.error).not.toHaveBeenCalled();
    expect(logs.warn).not.toHaveBeenCalled();
    expect(logs.debug).toHaveBeenCalledWith(
      expect.stringContaining(
        'code 1013 (try again later), reason "Try again later"',
      ),
    );
    await vi.advanceTimersByTimeAsync(500);
    const second = await socketAt(1);
    second.open();
    second.pong();
    expect(connected).toHaveBeenCalledTimes(1);
  });

  it("reconnects after a 1013 on an open connection, logging it at debug only", async () => {
    const connected = vi.fn();
    api.onWebSocketConnect(connected);
    const first = await socketAt(0);
    first.open();
    first.pong();
    // The server could not finish the connection's account check in time.
    first.serverClose(1013, "Try again");

    expect(logs.error).not.toHaveBeenCalled();
    expect(logs.warn).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(500);
    const second = await socketAt(1);
    second.open();
    second.pong();
    expect(connected).toHaveBeenCalledTimes(2);
  });

  it.each([
    {
      code: 1000,
      signedIn: true,
      level: "warn" as const,
      logged:
        "[BackendAPI] WebSocket connection closed: code 1000 (normal closure)",
    },
    {
      code: 1011,
      signedIn: true,
      level: "warn" as const,
      logged:
        "[BackendAPI] WebSocket connection closed: code 1011 (internal server error)",
    },
    {
      code: 1006,
      signedIn: false,
      level: "error" as const,
      logged:
        "[BackendAPI] WebSocket failed to connect: code 1006 (abnormal closure)",
    },
  ])(
    "still reports a $code close as before, and reconnects",
    async ({ code, signedIn, level, logged }) => {
      void api.connectWebSocket();
      const first = await socketAt(0);
      first.open();
      if (signedIn) first.pong();
      first.serverClose(code);

      expect(logs[level]).toHaveBeenCalledTimes(1);
      expect(logs[level]).toHaveBeenCalledWith(expect.stringContaining(logged));
      await vi.advanceTimersByTimeAsync(500);
      expect(FakeWebSocket.instances).toHaveLength(2);
    },
  );
});

function spyOnConsole() {
  return {
    error: vi.spyOn(console, "error").mockImplementation(() => undefined),
    warn: vi.spyOn(console, "warn").mockImplementation(() => undefined),
    debug: vi.spyOn(console, "debug").mockImplementation(() => undefined),
  };
}
