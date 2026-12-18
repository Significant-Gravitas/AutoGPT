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
    expect(keys.get("u1")).toBe("u1");
    expect(keys.get("a1")).toBe("a1");
  });

  it("keeps the streamed key when the saved copy carries the same tool call", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("streamed", "call-1")], known);
    const keys = assignStableRowKeys([assistant("s-seq-2", "call-1")], known);
    expect(keys.get("s-seq-2")).toBe("streamed");
  });

  it("leaves rows without tool calls on their own ids", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("streamed", "call-1")], known);
    const keys = assignStableRowKeys(
      [user("s-seq-1"), assistant("s-seq-3")],
      known,
    );
    expect(keys.get("s-seq-1")).toBe("s-seq-1");
    expect(keys.get("s-seq-3")).toBe("s-seq-3");
  });

  it("never gives two rows the same key", () => {
    const known = new Map<string, string>();
    assignStableRowKeys([assistant("streamed", "call-1", "call-2")], known);
    // The saved turn is split in two, both halves carry a known call.
    const keys = assignStableRowKeys(
      [assistant("seq-2", "call-1"), assistant("seq-3", "call-2")],
      known,
    );
    expect(new Set(keys.values()).size).toBe(2);
  });
});
