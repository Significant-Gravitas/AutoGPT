import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/actions", () => ({ getWebSocketToken: vi.fn() }));

import { getWebSocketToken } from "@/lib/auth/actions";
import BackendAPI from "../client";
import { FakeWebSocket } from "./websocket-fake";

// The server closes a socket with 1013, "Try again later", when its sign-in
// message comes late, when it has no room for the socket's streams, and when
// an open connection's account check times out. The client reconnects, so a
// 1013 stays below warn: Sentry turns every console.error and console.warn
// into an event, and the journeys fail any page that logs a console.error.
// Attempts that keep failing are reported, once.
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

  // Attempt `index` opens and is closed before it signs in; then the retry
  // after it is due: with Math.random at 0 a retry waits half its backoff
  // step, 15 s at most.
  async function failToConnect(index: number, code = 1013) {
    const socket = await socketAt(index);
    socket.open();
    socket.serverClose(code, code === 1013 ? "Try again later" : "");
    await vi.advanceTimersByTimeAsync(15_000);
  }

  function reports() {
    return logs.error.mock.calls
      .map(([message]) => String(message))
      .filter((message) => message.includes("times in a row"));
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

  it("reports attempts that keep failing once, at error level, with the close codes they saw", async () => {
    void api.connectWebSocket();
    const codes = [1013, 1013, 1006, 1013, 1011, 1013];
    for (const [index, code] of codes.entries()) {
      await failToConnect(index, code);
    }

    expect(reports()).toEqual([
      "[BackendAPI] WebSocket failed to connect 6 times in a row (close codes 1006, 1011, 1013)",
    ]);
    await failToConnect(6);
    await failToConnect(7, 1006);
    expect(reports()).toHaveLength(1);
  });

  it("does not report 1013s that a connection got through after", async () => {
    void api.connectWebSocket();
    for (let index = 0; index < 5; index++) await failToConnect(index);
    const recovered = await socketAt(5);
    recovered.open();
    recovered.pong();
    recovered.serverClose(1013, "Try again");
    await vi.advanceTimersByTimeAsync(15_000);
    for (let index = 6; index < 11; index++) await failToConnect(index);

    expect(logs.error).not.toHaveBeenCalled();
    expect(logs.warn).not.toHaveBeenCalled();
  });

  it("counts again from the first attempt of the next session", async () => {
    void api.connectWebSocket();
    for (let index = 0; index < 5; index++) await failToConnect(index);
    // Signed out, then in again.
    api.disconnectWebSocket();
    void api.connectWebSocket();
    for (let index = 6; index < 11; index++) await failToConnect(index);

    expect(logs.error).not.toHaveBeenCalled();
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
