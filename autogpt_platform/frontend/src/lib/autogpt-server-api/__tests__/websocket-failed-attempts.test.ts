import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/actions", () => ({ getWebSocketToken: vi.fn() }));

import { getWebSocketToken } from "@/lib/auth/actions";
import BackendAPI from "../client";
import { FakeWebSocket } from "./websocket-fake";

// A close the client retries logs on its own, a 1013 only at debug. A run of
// six failed attempts, connections that closed before they lasted 10 s, is
// reported once more at error level, so a client that keeps failing stays
// visible however quietly each close logs.
describe("BackendAPI WebSocket attempts that keep failing", () => {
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

  // The retry after it is due once this returns: with Math.random at 0 a
  // retry waits half its backoff step, 15 s at most.
  async function retried() {
    await vi.advanceTimersByTimeAsync(15_000);
  }

  // Attempt `index` is closed before it signs in.
  async function failToConnect(index: number, code = 1013) {
    const socket = await socketAt(index);
    socket.open();
    socket.serverClose(code, SERVER_REASONS[code] ?? "");
    await retried();
  }

  // Attempt `index` signs in, and the server closes it again at once, as when
  // its account check times out.
  async function signInThenClose(index: number) {
    const socket = await socketAt(index);
    socket.open();
    socket.pong();
    socket.serverClose(1013, "Try again");
    await retried();
  }

  function reports() {
    return logs.error.mock.calls
      .map(([message]) => String(message))
      .filter((message) => message.includes("attempts in a row"));
  }

  it("reports six failed attempts in a row once, at error level, with their close codes", async () => {
    void api.connectWebSocket();
    const codes = [1013, 1013, 1006, 1013, 1011, 1013];
    for (const [index, code] of codes.entries()) {
      await failToConnect(index, code);
    }

    expect(reports()).toEqual([
      "[BackendAPI] WebSocket failed 6 connection attempts in a row (close codes 1006, 1011, 1013)",
    ]);
    await failToConnect(6);
    await failToConnect(7, 1006);
    expect(reports()).toHaveLength(1);
  });

  it("reports connections that sign in and are closed again at once, once", async () => {
    void api.connectWebSocket();
    for (let index = 0; index < 6; index++) await signInThenClose(index);

    expect(logs.warn).not.toHaveBeenCalled();
    expect(logs.error).toHaveBeenCalledTimes(1);
    expect(reports()).toEqual([
      "[BackendAPI] WebSocket failed 6 connection attempts in a row (close codes 1013)",
    ]);
    await signInThenClose(6);
    await signInThenClose(7);
    expect(logs.error).toHaveBeenCalledTimes(1);
  });

  it("starts the count over once a connection has lasted", async () => {
    void api.connectWebSocket();
    for (let index = 0; index < 5; index++) await failToConnect(index);
    const lasting = await socketAt(5);
    lasting.open();
    lasting.pong();
    await vi.advanceTimersByTimeAsync(10_000);
    // Its own close is no failed attempt: it lasted.
    lasting.serverClose(1013, "Try again");
    await retried();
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

  it("logs each 4001 at info and reports a run of them once", async () => {
    void api.connectWebSocket();
    for (let index = 0; index < 5; index++) await failToConnect(index, 4001);
    expect(logs.error).not.toHaveBeenCalled();
    expect(logs.info).toHaveBeenCalledTimes(5);
    expect(logs.info).toHaveBeenLastCalledWith(
      expect.stringContaining("[BackendAPI] WebSocket sign-in not read"),
    );

    await failToConnect(5, 4001);
    expect(reports()).toEqual([
      "[BackendAPI] WebSocket failed 6 connection attempts in a row (close codes 4001)",
    ]);
  });

  it("neither counts a token fetch that fails nor starts the count over for one", async () => {
    const tokenFetch = vi.mocked(getWebSocketToken);
    for (let call = 0; call < 5; call++) {
      tokenFetch.mockResolvedValueOnce({ token: "test-token" });
    }
    for (let call = 0; call < 3; call++) {
      tokenFetch.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    }
    void api.connectWebSocket();
    for (let index = 0; index < 5; index++) await failToConnect(index);
    // Three token fetches fail, 15 s apart, before a socket opens again.
    await vi.advanceTimersByTimeAsync(60_000);

    const tokenFailures = logs.warn.mock.calls.filter(([message]) =>
      String(message).includes("Could not connect WebSocket"),
    );
    expect(tokenFailures).toHaveLength(3);
    expect(reports()).toHaveLength(0);
    await failToConnect(5);
    expect(reports()).toEqual([
      "[BackendAPI] WebSocket failed 6 connection attempts in a row (close codes 1013)",
    ]);
  });

  it("counts a sign-in the client stopped waiting for", async () => {
    void api.connectWebSocket();
    for (let index = 0; index < 6; index++) {
      const socket = await socketAt(index);
      socket.open();
      // No answer to the sign-in ping within 30 s: the client closes it, and
      // the browser reports the close of a socket the server stopped
      // answering.
      await vi.advanceTimersByTimeAsync(30_000);
      expect(socket.close).toHaveBeenCalledTimes(1);
      socket.serverClose(1006);
      await retried();
    }

    expect(reports()).toEqual([
      "[BackendAPI] WebSocket failed 6 connection attempts in a row (close codes 1006)",
    ]);
  });
});

const SERVER_REASONS: Record<number, string> = {
  1013: "Try again later",
  4001: "Missing authentication token",
};

function spyOnConsole() {
  return {
    error: vi.spyOn(console, "error").mockImplementation(() => undefined),
    warn: vi.spyOn(console, "warn").mockImplementation(() => undefined),
    info: vi.spyOn(console, "info").mockImplementation(() => undefined),
    debug: vi.spyOn(console, "debug").mockImplementation(() => undefined),
  };
}
