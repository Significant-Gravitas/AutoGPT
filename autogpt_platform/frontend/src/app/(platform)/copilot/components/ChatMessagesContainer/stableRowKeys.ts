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
 * The React key of each row, in order, kept for as long as its turn is on
 * screen. Rows are keyed by these alone, never by their message ids.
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
): string[] {
  const taken = new Set<string>();
  return rows.map((message) => {
    const calls = message.role === "assistant" ? toolCallIds(message) : [];
    const inherited = calls
      .map((id) => known.get(id))
      .find((key): key is string => key !== undefined && !taken.has(key));
    let key = inherited ?? message.id;
    // A row's own id can already be taken. When a follow-up taken in mid-turn
    // splits a row, the half above keeps the row's key, for the cards it
    // holds, and the half below still carries the message's id. That half
    // gets the id with a count after it, raised until no row in this pass has
    // the key: `taken` holds every key given out.
    for (let count = 1; taken.has(key); count++) {
      key = `${message.id}~${count}`;
    }
    taken.add(key);
    for (const id of calls) known.set(id, key);
    return key;
  });
}
