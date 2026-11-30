import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/actions", () => ({ getWebSocketToken: vi.fn() }));

import { getWebSocketToken } from "@/lib/auth/actions";
import {
  clearWebSocketDisconnectIntent,
  setWebSocketDisconnectIntent,
} from "@/lib/auth/helpers";
import BackendAPI from "../client";
import type { GraphExecutionID } from "../types";
import { FakeWebSocket } from "./websocket-fake";

describe("WebSocket authentication and recovery", () => {
  let api: BackendAPI;
  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("WebSocket", FakeWebSocket);
    FakeWebSocket.instances = [];
    vi.mocked(getWebSocketToken)
      .mockReset()
      .mockResolvedValue({ token: "test-token" });
    api = new BackendAPI("http://test", "ws://test/ws");
  });
  afterEach(() => {
    api.disconnectWebSocket();
    clearWebSocketDisconnectIntent();
    vi.clearAllTimers();
    vi.unstubAllGlobals();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });
  async function socketAt(index = 0) {
    await vi.waitFor(
      () => expect(FakeWebSocket.instances.length).toBeGreaterThan(index),
      { interval: 1 },
    );
    return FakeWebSocket.instances[index];
  }

  it("connects again after a 4001 from a backend that expects the token in the URL", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const info = vi.spyOn(console, "info").mockImplementation(() => {});
    const connected = vi.fn();
    api.onWebSocketConnect(connected);
    void api.connectWebSocket();
    const first = await socketAt();
    first.open();
    first.serverClose(4001);
    // Expected while such a backend is still deployed, so not reported.
    expect(error).not.toHaveBeenCalled();
    expect(info).toHaveBeenCalledWith(
      expect.stringContaining("WebSocket sign-in not read; retrying"),
    );
    await vi.advanceTimersByTimeAsync(2000);
    const second = await socketAt(1);
    second.open();
    second.pong();
    expect(connected).toHaveBeenCalledTimes(1);
  });

  it.each([4002, 4003, 4004])(
    "does not report authenticated connection or retry after close %s",
    async (code) => {
      const connected = vi.fn();
      const disconnected = vi.fn();
      api.onWebSocketConnect(connected);
      api.onWebSocketDisconnect(disconnected);
      const socket = await socketAt();
      socket.open();
      expect(connected).not.toHaveBeenCalled();
      const lateSubscriber = vi.fn();
      api.onWebSocketConnect(lateSubscriber);
      expect(lateSubscriber).not.toHaveBeenCalled();
      socket.serverClose(code);
      await vi.advanceTimersByTimeAsync(60_000);
      expect(FakeWebSocket.instances).toHaveLength(1);
      expect(disconnected).not.toHaveBeenCalled();
    },
  );

  it("renews a legacy token after the server cutoff without losing a waiting subscription", async () => {
    vi.mocked(getWebSocketToken)
      .mockResolvedValueOnce({ token: "legacy-token" })
      .mockResolvedValueOnce({ token: "renewed-session-token" });
    const connected = vi.fn();
    api.onWebSocketConnect(connected);
    const executionID =
      "00000000-0000-4000-8000-000000000001" as GraphExecutionID;
    const subscription = api.subscribeToGraphExecution(executionID);
    const legacy = await socketAt();
    legacy.open();
    legacy.serverClose(1013);
    await vi.advanceTimersByTimeAsync(1000);
    const renewed = await socketAt(1);
    renewed.open();
    renewed.pong();
    await subscription;
    expect(getWebSocketToken).toHaveBeenCalledTimes(2);
    expect(connected).toHaveBeenCalledTimes(1);
    expect(renewed.send).toHaveBeenLastCalledWith(
      JSON.stringify({
        method: "subscribe_graph_execution",
        data: { graph_exec_id: executionID },
      }),
    );
  });

  it("waits for a pong before subscriptions and connects exactly once", async () => {
    const connected = vi.fn();
    api.onWebSocketConnect(connected);
    const executionID =
      "00000000-0000-4000-8000-000000000001" as GraphExecutionID;
    const subscription = api.subscribeToGraphExecution(executionID);
    const socket = await socketAt();
    socket.open();
    expect(
      socket.send.mock.calls.map(([data]) => JSON.parse(data).method),
    ).toEqual(["authenticate", "heartbeat"]);
    expect(connected).not.toHaveBeenCalled();
    socket.pong();
    await subscription;
    socket.pong();
    expect(connected).toHaveBeenCalledTimes(1);
    expect(socket.send).toHaveBeenLastCalledWith(
      JSON.stringify({
        method: "subscribe_graph_execution",
        data: { graph_exec_id: executionID },
      }),
    );
  });

  it.each([
    { token: null },
    { token: null, error: "Session rejected", retryable: false },
  ])(
    "settles without connecting when no token is issued: %s",
    async (result) => {
      vi.mocked(getWebSocketToken).mockResolvedValueOnce(result);
      await api.connectWebSocket();
      expect(FakeWebSocket.instances).toHaveLength(0);
      const next = api.connectWebSocket();
      const socket = await socketAt();
      socket.open();
      socket.pong();
      await next;
    },
  );

  it("settles pending token recovery when explicitly disconnected", async () => {
    vi.mocked(getWebSocketToken).mockRejectedValueOnce(
      new Error("unavailable"),
    );
    const pending = api.connectWebSocket();
    await vi.advanceTimersByTimeAsync(0);
    api.disconnectWebSocket();
    await pending;
    expect(FakeWebSocket.instances).toHaveLength(0);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("does not fetch a token while logout intent is present", async () => {
    setWebSocketDisconnectIntent();
    await api.connectWebSocket();
    expect(getWebSocketToken).not.toHaveBeenCalled();
  });

  it("keeps heartbeats and incoming events working after authentication", async () => {
    const connected = vi.fn();
    const notification = vi.fn();
    api.onWebSocketConnect(connected);
    api.onWebSocketMessage("notification", notification);
    const socket = await socketAt();
    socket.open();
    socket.pong();
    socket.onmessage?.(
      new MessageEvent("message", {
        data: JSON.stringify({
          method: "notification",
          data: { id: "notice" },
        }),
      }),
    );
    expect(notification).toHaveBeenCalledWith({ id: "notice" });
    await vi.advanceTimersByTimeAsync(100_000);
    expect(JSON.parse(socket.send.mock.lastCall![0])).toMatchObject({
      method: "heartbeat",
      data: "ping",
    });
    socket.pong();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(socket.close).not.toHaveBeenCalled();
    expect(connected).toHaveBeenCalledTimes(1);
  });

  it("retries initial 1013 closes quietly at info level and escalates after repeated 1013 failures (#17575)", async () => {
    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    const consoleInfo = vi
      .spyOn(console, "info")
      .mockImplementation(() => undefined);
    vi.spyOn(Math, "random").mockReturnValue(0);

    void api.connectWebSocket();

    const first = await socketAt(0);
    first.open();
    first.serverClose(1013);
    expect(consoleError).not.toHaveBeenCalled();
    expect(consoleInfo).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(500);
    const second = await socketAt(1);
    second.open();
    second.serverClose(1013);
    expect(consoleError).not.toHaveBeenCalled();
    expect(consoleInfo).toHaveBeenCalledTimes(2);

    await vi.advanceTimersByTimeAsync(1000);
    const third = await socketAt(2);
    third.open();
    third.serverClose(1013);
    expect(consoleError).toHaveBeenCalledTimes(1);
    expect(consoleError).toHaveBeenCalledWith(
      expect.stringContaining("code 1013 (try again later)"),
    );

    await vi.advanceTimersByTimeAsync(2000);
    const fourth = await socketAt(3);
    fourth.open();
    fourth.pong();
    await vi.advanceTimersByTimeAsync(0);
    fourth.serverClose(1013);
    // Connected close logs warn, not error, and resets the connecting streak.
    expect(consoleError).toHaveBeenCalledTimes(1);
  });
});
