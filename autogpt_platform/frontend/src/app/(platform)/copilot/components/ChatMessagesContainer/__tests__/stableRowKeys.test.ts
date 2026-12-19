import type { UIMessage } from "ai";
import { describe, expect, it } from "vitest";
import { assignStableRowKeys } from "../stableRowKeys";

function assistant(id: string, ...toolCallIds: string[]): UIMessage {
  return {
    id,
    role: "assistant",
    parts: toolCallIds.map((toolCallId) => ({
      type: "tool-connect",
      toolCallId,
      state: "output-available",
      input: {},
      output: {},
    })) as UIMessage["parts"],
  };
}

function user(id: string): UIMessage {
  return { id, role: "user", parts: [{ type: "text", text: "hi" }] };
}

describe("assignStableRowKeys", () => {
  it("keys a row by its own id when nothing was seen before", () => {
    const keys = assignStableRowKeys(
      [user("u1"), assistant("a1", "call-1")],
      new Map(),
    );
    expect(keys).toEqual(["u1", "a1"]);
  });

  it("keeps the streamed key when the saved copy carries the same tool call", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("streamed", "call-1")], known);
    const keys = assignStableRowKeys([assistant("s-seq-2", "call-1")], known);
    expect(keys).toEqual(["streamed"]);
  });

  it("leaves rows without tool calls on their own ids", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("streamed", "call-1")], known);
    const keys = assignStableRowKeys(
      [user("s-seq-1"), assistant("s-seq-3")],
      known,
    );
    expect(keys).toEqual(["s-seq-1", "s-seq-3"]);
  });

  it("gives the streamed key to the first half of a turn saved in two", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("streamed", "call-1", "call-2")], known);
    const keys = assignStableRowKeys(
      [assistant("seq-2", "call-1"), assistant("seq-3", "call-2")],
      known,
    );
    expect(keys).toEqual(["streamed", "seq-3"]);
  });

  it("keeps both halves of a turn a follow-up split on their keys once saved", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("m1", "call-1")], known);
    // The half above the follow-up holds the card the user may have open, so
    // it keeps the row's key; the half below still carries the message id.
    const split = assignStableRowKeys(
      [
        assistant("m1#seg0", "call-1"),
        user("midturn-f1"),
        assistant("m1", "call-2"),
      ],
      known,
    );
    expect(split).toEqual(["m1", "midturn-f1", "m1~1"]);

    const saved = assignStableRowKeys(
      [
        assistant("s-seq-2", "call-1"),
        user("s-seq-3"),
        assistant("s-seq-4", "call-2"),
      ],
      known,
    );
    expect(saved).toEqual(["m1", "s-seq-3", "m1~1"]);
  });

  it("never gives a row a key another row was given", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("m1", "call-1")], known);
    // A row whose own id is the fallback the split would reach for first.
    const keys = assignStableRowKeys(
      [assistant("m1#seg0", "call-1"), user("m1~1"), assistant("m1")],
      known,
    );
    expect(keys).toEqual(["m1", "m1~1", "m1~2"]);
  });
});
