import type { UIMessage } from "ai";

import { deduplicateMessages } from "../helpers";
import { TURN_PAUSED_PART_TYPE } from "../turnPause";
import { hasSpecialMarker } from "./messageMarkers";

/**
 * Strip replayed leading text from assistant messages.
 *
 * **Why this exists**: the Claude Agent SDK with `--resume` replays the
 * previous turn's assistant text at the start of the next turn's assistant
 * message. Left unchecked, the UI shows the same greeting/response twice
 * (once under Turn N−1's user bubble, again at the top of Turn N). We
 * detect and strip that replayed prefix so each turn stays anchored to its
 * own user message.
 *
 * **How** (three cases, evaluated against the longest matching earlier
 * assistant text):
 *
 * 1. earlier **equals** current → pure replay; drop the current message.
 * 2. earlier is a **strict prefix** of current → strip those leading chars
 *    from the current message's text parts (preserving non-text parts).
 * 3. current is a **strict prefix** of earlier (live-streaming catch-up) →
 *    drop the current message. Once its text grows past the earlier one,
 *    case 2 takes over.
 *
 * Comparison is by concatenated text content rather than by part index
 * because `--resume` interleaves different step-boundary part layouts, so
 * a structural prefix match is unreliable. Claude only replays TEXT at the
 * top of the next turn in practice, so text-only comparison covers the
 * cases we see.
 *
 * A card (an error, a system note, a Paused card) is a row the backend
 * writes, never replayed text. So a message carrying one is never dropped,
 * only stripped of its replayed text, and a message ending on an error or a
 * note is never the earlier text: a retried answer that opens with the same
 * words as the failed reply keeps them.
 */
export function stripReplayPrefix(raw: UIMessage[]): UIMessage[] {
  const deduped = withoutSeededCopies(deduplicateMessages(raw));
  const texts = deduped.map(concatText);
  const sources = deduped.map((msg, i) => (hasMarker(msg) ? "" : texts[i]));
  const matches = reuseReplayMatches(texts, sources);
  const out: UIMessage[] = [];

  for (let i = 0; i < deduped.length; i++) {
    const msg = deduped[i];
    if (msg.role !== "assistant" || !texts[i]) {
      out.push(msg);
      continue;
    }

    const match = (matches[i] ??= findLongestReplay(texts[i], sources, i));
    if (match.drop && !hasCard(msg)) continue;
    const stripLen = match.drop ? texts[i].length : match.stripLen;
    if (stripLen === 0) {
      out.push(msg);
      continue;
    }
    const trimmed = stripLeadingTextChars(msg, stripLen);
    if (trimmed !== null) out.push(trimmed);
  }
  // Same array back when nothing changed, so memos keyed on it hold.
  return isSameList(out, raw) ? raw : out;
}

/**
 * Drop the copy a resumed turn's message opens with.
 *
 * On a GET-resume `useChat` seeds the replayed turn from the assistant
 * message the list ends on, so that turn's message starts with every part of
 * the bubble before it, cards and tool calls as well as text, ahead of its
 * own. The text alone is caught below as a replay; the rest would draw a
 * second time. Only an exact copy of the whole bubble right before it goes.
 */
function withoutSeededCopies(messages: UIMessage[]): UIMessage[] {
  const kept = messages.flatMap((message, i) => {
    const previous = messages[i - 1];
    if (message.role !== "assistant" || previous?.role !== "assistant") {
      return [message];
    }
    const seeded = previous.parts;
    if (seeded.length === 0 || seeded.length > message.parts.length) {
      return [message];
    }
    const isSeeded = seeded.every(
      (part, k) => partKey(part) === partKey(message.parts[k]),
    );
    if (!isSeeded) return [message];
    const own = message.parts.slice(seeded.length);
    return own.length > 0 ? [{ ...message, parts: own }] : [];
  });
  return isSameList(kept, messages) ? messages : kept;
}

function isSameList(a: UIMessage[], b: UIMessage[]): boolean {
  return a.length === b.length && a.every((message, i) => message === b[i]);
}

// Cheap identity for a part: never serialises a tool's output, which can be
// large and this runs on every streamed delta.
function partKey(part: UIMessage["parts"][number]): string {
  if ("text" in part && typeof part.text === "string") {
    return `${part.type}:${part.text}`;
  }
  if ("toolCallId" in part) return `${part.type}:${part.toolCallId}`;
  return JSON.stringify(part);
}

interface ReplayMatch {
  drop: boolean;
  stripLen: number;
}

let previousReplayScan: {
  texts: string[];
  sources: string[];
  matches: (ReplayMatch | undefined)[];
} = { texts: [], sources: [], matches: [] };

/**
 * The replay match of message `i` depends only on `texts[i]` and
 * `sources[0..i)`. While a reply streams, only the newest message changes, so
 * the matches of the longest prefix shared with the previous call are carried
 * over instead of re-running the pairwise scan over the whole conversation.
 * The returned array is filled in by the caller and kept for the next call.
 */
function reuseReplayMatches(
  texts: string[],
  sources: string[],
): (ReplayMatch | undefined)[] {
  const previous = previousReplayScan;
  const limit = Math.min(texts.length, previous.texts.length);
  let shared = 0;
  while (
    shared < limit &&
    texts[shared] === previous.texts[shared] &&
    sources[shared] === previous.sources[shared]
  ) {
    shared++;
  }
  const matches = previous.matches.slice(0, shared);
  previousReplayScan = { texts, sources, matches };
  return matches;
}

function concatText(msg: UIMessage): string {
  return (msg.parts ?? [])
    .map((p) => (isComparedText(p) ? p.text : ""))
    .join("");
}

// A marker (an error card, a system note) is a row the backend writes, never
// text `--resume` replays: the same card after a retry is a second failure.
function isComparedText(
  part: UIMessage["parts"][number],
): part is Extract<UIMessage["parts"][number], { text: string }> {
  return "text" in part && typeof part.text === "string" && !isMarker(part);
}

function isMarker(part: UIMessage["parts"][number]): boolean {
  return (
    "text" in part &&
    typeof part.text === "string" &&
    hasSpecialMarker(part.text)
  );
}

function hasMarker(msg: UIMessage): boolean {
  return (msg.parts ?? []).some(isMarker);
}

function hasCard(msg: UIMessage): boolean {
  return (msg.parts ?? []).some(
    (part) => part.type === TURN_PAUSED_PART_TYPE || isMarker(part),
  );
}

/**
 * Return either `{ drop: true }` if the current message should be removed,
 * or `{ stripLen }` with the number of leading text chars to strip (0 =
 * keep as-is). `sources` holds each earlier message's text, or "" for one
 * that is never replayed.
 */
function findLongestReplay(
  myText: string,
  sources: string[],
  i: number,
): ReplayMatch {
  let stripLen = 0;

  for (let j = 0; j < i; j++) {
    const earlier = sources[j];
    if (!earlier) continue;

    if (myText.startsWith(earlier)) {
      // Case 1 + 2: earlier is a leading prefix of current.
      if (earlier.length < stripLen) continue;
      if (earlier.length === myText.length) return { drop: true, stripLen };
      stripLen = earlier.length;
    } else if (earlier.startsWith(myText)) {
      // Case 3: live-streaming replay is still catching up.
      return { drop: true, stripLen };
    }
  }
  return { drop: false, stripLen };
}

/**
 * Drop the leading `n` characters of text from *msg*'s parts, preserving
 * non-text parts (step-start/finish, tool-*) unchanged. Returns `null` if
 * the result would be empty (all text consumed and no structural parts).
 */
function stripLeadingTextChars(msg: UIMessage, n: number): UIMessage | null {
  const trimmed: UIMessage["parts"] = [];
  let remaining = n;

  for (const part of msg.parts ?? []) {
    if (remaining === 0) {
      trimmed.push(part);
      continue;
    }
    if (isComparedText(part)) {
      if (part.text.length <= remaining) {
        remaining -= part.text.length;
        continue; // drop entire part
      }
      trimmed.push({ ...part, text: part.text.slice(remaining) });
      remaining = 0;
    } else {
      trimmed.push(part);
    }
  }

  const empty =
    trimmed.length === 0 ||
    trimmed.every(
      (p) => "text" in p && typeof p.text === "string" && p.text.length === 0,
    );
  return empty ? null : { ...msg, parts: trimmed };
}
