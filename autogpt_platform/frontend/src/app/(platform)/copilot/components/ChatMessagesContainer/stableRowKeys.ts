import type { UIDataTypes, UIMessage, UITools } from "ai";

type ChatMessage = UIMessage<unknown, UIDataTypes, UITools>;

/** Tool call ids that a message carries. They are the one thing a streamed
 *  message and the saved copy that replaces it share. */
function toolCallIds(message: ChatMessage): string[] {
  const ids: string[] = [];
  for (const part of message.parts) {
    const id = (part as { toolCallId?: unknown }).toolCallId;
    if (typeof id === "string" && id) ids.push(id);
  }
  return ids;
}

/**
 * The React key each row keeps for as long as its turn is on screen.
 *
 * When a turn ends, the streamed message ids (`uuid`s) give way to the saved
 * `<session>-seq-N` ids. Keyed by id, every row is torn down and rebuilt at
 * that moment, and whatever the user had open in it goes with it: a connect
 * dialog, and the sign-in window the dialog started.
 *
 * An assistant row that carries tool calls keeps the key its calls already
 * had, so the saved copy lands on the same mounted row. Anything else keeps
 * its own id. `known` remembers key by tool call id between renders.
 */
export function assignStableRowKeys(
  rows: ChatMessage[],
  known: Map<string, string>,
): Map<string, string> {
  const keys = new Map<string, string>();
  const taken = new Set<string>();
  for (const message of rows) {
    const calls = message.role === "assistant" ? toolCallIds(message) : [];
    const inherited = calls
      .map((id) => known.get(id))
      .find((key): key is string => key !== undefined && !taken.has(key));
    let key = inherited ?? message.id;
    // Two rows must never share a key; fall back to the row's own id.
    if (taken.has(key)) key = `${message.id}`;
    while (taken.has(key)) key = `${key}~`;
    taken.add(key);
    keys.set(message.id, key);
    for (const id of calls) known.set(id, key);
  }
  return keys;
}
