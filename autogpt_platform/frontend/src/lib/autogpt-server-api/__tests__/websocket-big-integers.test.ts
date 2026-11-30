import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/auth/actions", () => ({ getWebSocketToken: vi.fn() }));

import { getWebSocketToken } from "@/lib/auth/actions";
import BackendAPI from "../client";
import { FakeWebSocket } from "./websocket-fake";

describe("run updates over the WebSocket", () => {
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
    vi.clearAllTimers();
    vi.unstubAllGlobals();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  async function connectedSocket() {
    const connected = vi.fn();
    api.onWebSocketConnect(connected);
    void api.connectWebSocket();
    await vi.waitFor(
      () => expect(FakeWebSocket.instances).toHaveLength(1),
      { interval: 1 },
    );
    const socket = FakeWebSocket.instances[0];
    socket.open();
    socket.pong();
    expect(connected).toHaveBeenCalledTimes(1);
    return socket;
  }

  // A frame as the server writes it: an integer is a bare JSON number with
  // every digit, which a JavaScript object literal couldn't carry.
  function receiveText(socket: FakeWebSocket, text: string) {
    socket.onmessage?.(new MessageEvent("message", { data: text }));
  }

  it("hands a step's integers beyond 2^53 to the view with every digit", async () => {
    const socket = await connectedSocket();
    const received = vi.fn();
    api.onWebSocketMessage("node_execution_event", received);

    receiveText(
      socket,
      `{"method":"node_execution_event","data":{"graph_exec_id":"execution-1","node_exec_id":"node-execution-1","node_id":"node-1","block_id":"block-1","status":"COMPLETED","input_data":{"value":9007199254740993},"output_data":{"result":[9223372036854775807,-9007199254740993,42,1.5]},"add_time":"2026-11-30T09:00:00Z","queue_time":null,"start_time":null,"end_time":null}}`,
    );

    expect(received).toHaveBeenCalledTimes(1);
    const result = received.mock.calls[0][0];
    expect(result.input_data).toEqual({ value: "9007199254740993" });
    expect(result.output_data).toEqual({
      result: ["9223372036854775807", "-9007199254740993", 42, 1.5],
    });
    expect(result.add_time).toEqual(new Date("2026-11-30T09:00:00Z"));
  });

  it("hands a run's integers beyond 2^53 to the view with every digit", async () => {
    const socket = await connectedSocket();
    const received = vi.fn();
    api.onWebSocketMessage("graph_execution_event", received);

    receiveText(
      socket,
      `{"method":"graph_execution_event","data":{"id":"execution-1","graph_id":"graph-1","status":"COMPLETED","inputs":{"n":9007199254740993},"outputs":{"out":[9007199254740993]},"started_at":"2026-11-30T09:00:00Z","ended_at":"2026-11-30T09:00:01Z"}}`,
    );

    expect(received).toHaveBeenCalledTimes(1);
    const run = received.mock.calls[0][0];
    expect(run.inputs).toEqual({ n: "9007199254740993" });
    expect(run.outputs).toEqual({ out: ["9007199254740993"] });
  });
});
