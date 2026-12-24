import { toast } from "@/components/molecules/Toast/use-toast";
import type { UIMessage } from "ai";
import { useEffect, useRef } from "react";

import {
  deduplicateMessages,
  hasInProgressAssistantParts,
  resolveInterruptedMessage,
} from "./helpers";
import {
  extractDbSequence,
  storedRowOf,
} from "./helpers/convertChatSessionToUiMessages";
import { CANCELLED_MARKER } from "./useCopilotStop";

const PROMOTED_BUBBLE_ID_PREFIX = "promoted-";

interface ReplaceOptions {
  /** Re-attach a stopped answer the stored rows end before. */
  keepStopped: boolean;
  /** Keep the sends on screen no stored row accounts for yet. */
  keepSends: boolean;
}

/**
 * Put the stored rows on screen in place of what this tab drew, keeping the
 * older history the window no longer holds and what only this tab has.
 */
function replaceWithStored(
  prev: UIMessage[],
  stored: UIMessage[],
  { keepStopped, keepSends }: ReplaceOptions,
): UIMessage[] {
  const sends = keepSends ? localSends(prev, stored) : NO_LOCAL_SENDS;
  const retained = retainOlderHistory(prev, stored, sends.aboveWindow);
  const replaced = preservePromotedUserBubbles(
    prev,
    keepStopped ? preserveStoppedAssistantMessage(prev, retained) : retained,
  );
  return sends.belowWindow.length > 0
    ? [...replaced, ...sends.belowWindow]
    : replaced;
}

/**
 * The hydrated payload is only the backend's most-recent tail window (the
 * `GET /sessions` endpoint returns the latest ~50 messages). That window
 * slides forward as the conversation grows, so a blind force-replace would
 * drop every in-memory message older than the new window's oldest sequence —
 * tearing a hole between the live state and any older history the user
 * already scrolled back to (`pagedMessages`), which scroll-back can't refill
 * (it only fetches messages older than what's loaded). See SECRT-2424.
 *
 * Keep the `prev` messages whose rows all predate the window so the
 * force-hydrated result stays contiguous with the older history. Both arrays
 * are in ascending DB-sequence order, so those messages are the leading run
 * before the first one whose last stored row reaches the window's first row —
 * a single slice. A send sent before the window (`keptSends`) stays in that
 * run; one the run ends before goes just before the window, so none is lost.
 * Other streaming / idx-fallback rows (no `-seq-N` id) carry no sequence
 * and mark the end of that run; they are excluded because they already live
 * inside the refetched window. The message that ends the run can still hold
 * rows from before the window; `withRowsBeforeWindow` keeps them.
 */
function retainOlderHistory(
  prev: UIMessage[],
  hydrated: UIMessage[],
  keptSends: ReadonlySet<UIMessage>,
): UIMessage[] {
  const windowStart = firstStoredRow(hydrated);
  if (windowStart === null) return hydrated;

  const windowStartIndex = prev.findIndex((message) => {
    if (keptSends.has(message)) return false;
    const lastRow = lastStoredRow(message);
    return lastRow === null || lastRow >= windowStart;
  });
  const olderCount = windowStartIndex === -1 ? prev.length : windowStartIndex;
  const refreshed = withRowsBeforeWindow(
    prev[olderCount],
    hydrated,
    windowStart,
  );
  // A stopped answer this tab streamed ends the run; a follow-up sent behind
  // it still goes above the window.
  const older = [
    ...prev.slice(0, olderCount),
    ...prev.slice(olderCount).filter((message) => keptSends.has(message)),
  ];
  if (older.length === 0) return refreshed;

  return [...older, ...refreshed];
}

/**
 * A turn's assistant, reasoning and tool rows draw one bubble, named after its
 * last row. A window that starts partway through such a turn opens with a
 * bubble holding only the turn's later rows, so put the parts of its earlier
 * rows, which only the screen's copy has, back in front. The window's copy
 * names the turn after its latest row, as a reload does, which is a later one
 * than the screen's once the turn has grown.
 */
function withRowsBeforeWindow(
  shown: UIMessage | undefined,
  hydrated: UIMessage[],
  windowStart: number,
): UIMessage[] {
  const [first, ...rest] = hydrated;
  if (
    !shown ||
    shown.role !== "assistant" ||
    first.role !== "assistant" ||
    extractDbSequence(shown) === null ||
    extractDbSequence(first) === null
  )
    return hydrated;
  const earlier = partsBeforeRow(shown.parts, windowStart);
  if (earlier.length === 0) return hydrated;
  return [
    { ...shown, id: first.id, parts: [...earlier, ...first.parts] },
    ...rest,
  ];
}

/**
 * The parts drawn from rows before `row`. A bubble's parts follow its rows, so
 * they are the run up to the last part known to come from such a row.
 */
function partsBeforeRow(
  parts: UIMessage["parts"],
  row: number,
): UIMessage["parts"] {
  const end = parts.findLastIndex((part) => (storedRowOf(part) ?? row) < row);
  return parts.slice(0, end + 1);
}

function getMessageText(message: UIMessage): string {
  return message.parts
    .map((part) => (part.type === "text" && "text" in part ? part.text : ""))
    .join("\n\n")
    .trim();
}

/**
 * When force-hydrating after a stream ends, replace the in-memory messages
 * with the canonical DB state — but preserve any ``promoted-*`` bubbles
 * (mid-turn or auto-continue chip promotions) whose text isn't reflected in
 * the hydrated user messages yet. This covers the rare case where Claude
 * already saw the queued message (via mid-turn injection) but the persist
 * step rolled back, so the DB row never landed; without this guard, the
 * user sees their message disappear from the feed even though the LLM
 * responded to it.
 */
function preservePromotedUserBubbles(
  prev: UIMessage[],
  hydrated: UIMessage[],
): UIMessage[] {
  const promoted = prev.filter(isPromotedBubble);
  if (promoted.length === 0) return hydrated;

  const hydratedUserText = hydrated
    .filter((m) => m.role === "user")
    .map(getMessageText)
    .join("\n\n");

  const orphans = promoted.filter((bubble) => {
    const bubbleText = getMessageText(bubble);
    if (!bubbleText) return false;
    return !hydratedUserText.includes(bubbleText);
  });
  if (orphans.length === 0) return hydrated;

  return [...hydrated, ...orphans];
}

interface LocalSends {
  /** Sent before the window's first row: each stays above it. */
  aboveWindow: ReadonlySet<UIMessage>;
  /** Not written yet, where the window would hold their rows: below it. */
  belowWindow: UIMessage[];
}

const NO_LOCAL_SENDS: LocalSends = { aboveWindow: new Set(), belowWindow: [] };

/**
 * The sends on screen no stored row accounts for yet: a send the backend took
 * but has not written (a follow-up queued behind a stopped turn's teardown,
 * SECRT-2843) stays until a user row with its text lands after the row it was
 * sent behind; each row answers for one bubble. One sent before the window's
 * first row may have been written before it, where the window cannot say, so
 * it stays above the window rather than vanish.
 */
function localSends(prev: UIMessage[], stored: UIMessage[]): LocalSends {
  // With no stored row drawn yet, nothing says which sends the backend took;
  // a first send refused before it was saved is one of them.
  if (!prev.some((message) => extractDbSequence(message) !== null))
    return NO_LOCAL_SENDS;
  const windowStart = firstStoredRow(stored);
  const bubbles = localUserBubbles(prev);
  const claimed = new Set<number>();
  // A promoted bubble's row is its own, so a later bubble with the same text
  // cannot take it.
  for (const bubble of bubbles.filter((b) => isPromotedBubble(b.message))) {
    const rowIndex = findUnclaimedUserRow(stored, claimed, bubble);
    if (rowIndex !== -1) claimed.add(rowIndex);
  }
  const aboveWindow = new Set<UIMessage>();
  const belowWindow: UIMessage[] = [];
  for (const bubble of bubbles.filter((b) => !isPromotedBubble(b.message))) {
    const rowIndex = findUnclaimedUserRow(stored, claimed, bubble);
    if (rowIndex !== -1) claimed.add(rowIndex);
    else if (windowStart === null || bubble.sentAfter >= windowStart - 1)
      belowWindow.push(bubble.message);
    else aboveWindow.add(bubble.message);
  }
  return { aboveWindow, belowWindow };
}

interface LocalBubble {
  message: UIMessage;
  text: string;
  /** Sequence of the last stored row before it; -1 when there is none. */
  sentAfter: number;
}

function localUserBubbles(prev: UIMessage[]): LocalBubble[] {
  const bubbles: LocalBubble[] = [];
  let sentAfter = -1;
  for (const message of prev) {
    const seq = lastStoredRow(message);
    if (seq !== null) {
      sentAfter = seq;
      continue;
    }
    const text = message.role === "user" ? getMessageText(message) : "";
    if (text) bubbles.push({ message, text, sentAfter });
  }
  return bubbles;
}

function findUnclaimedUserRow(
  hydrated: UIMessage[],
  claimed: Set<number>,
  { text, sentAfter }: LocalBubble,
): number {
  return hydrated.findIndex(
    (row, index) =>
      !claimed.has(index) &&
      row.role === "user" &&
      (extractDbSequence(row) ?? -1) > sentAfter &&
      getMessageText(row).includes(text),
  );
}

/** The first stored row the messages draw, which their ids do not name. */
function firstStoredRow(messages: UIMessage[]): number | null {
  const first = messages.find((message) => extractDbSequence(message) !== null);
  if (!first) return null;
  for (const part of first.parts) {
    const row = storedRowOf(part);
    if (row !== null) return row;
  }
  return extractDbSequence(first);
}

/**
 * The last stored row a message draws. Its id names one row; a task-list
 * result folded in after that row (an orphan TodoWrite result) is a later one
 * that only its part records.
 */
function lastStoredRow(message: UIMessage): number | null {
  const named = extractDbSequence(message);
  if (named === null) return null;
  let last = named;
  for (const part of message.parts) {
    last = Math.max(last, storedRowOf(part) ?? last);
  }
  return last;
}

function newestStoredRow(messages: UIMessage[]): number | null {
  for (let index = messages.length - 1; index >= 0; index--) {
    const row = lastStoredRow(messages[index]);
    if (row !== null) return row;
  }
  return null;
}

/**
 * Rows saved after everything on screen, which this tab never streamed:
 * another tab's turn, or a background follow-up. The latest-rows window
 * slides rather than grows, so a later row, not a longer list, shows them.
 */
function hasLaterStoredRow(prev: UIMessage[], hydrated: UIMessage[]) {
  const shown = newestStoredRow(prev);
  const latest = newestStoredRow(hydrated);
  return shown !== null && latest !== null && latest > shown;
}

function isPromotedBubble(message: UIMessage): boolean {
  return (
    typeof message.id === "string" &&
    message.id.startsWith(PROMOTED_BUBBLE_ID_PREFIX)
  );
}

/**
 * A stopped turn is finalised client-side — ``useCopilotStop`` appends the
 * cancellation marker — and the backend persists nothing for it, so a blind
 * force-replace drops the partial answer and the marker with it, and the error
 * banner that marker suppresses takes the stopped card's place. Re-attach the
 * local bubble while the hydrated view still ends on the user's prompt.
 */
function preserveStoppedAssistantMessage(
  prev: UIMessage[],
  hydrated: UIMessage[],
): UIMessage[] {
  const stopped = prev[prev.length - 1];
  if (stopped?.role !== "assistant") return hydrated;
  const isStopped = stopped.parts.some(
    (part) => part.type === "text" && part.text.includes(CANCELLED_MARKER),
  );
  if (!isStopped) return hydrated;
  if (hydrated[hydrated.length - 1]?.role !== "user") return hydrated;
  return [...hydrated, stopped];
}

type ChatStatus = "submitted" | "streaming" | "ready" | "error";

// Survive remount on session re-entry: useRef would reset every time
// CopilotPage's <Component key={sessionId}/> remounts the tree, causing
// the "previous response was interrupted" toast to fire again on every
// re-entry into an affected session. Module-scoped so it persists for
// the page lifetime.
const sessionsWithInterruptedToastShown = new Set<string>();

interface Args {
  /**
   * Active session id. Used to key the "interrupted-toast already shown"
   * ledger so the warning fires at most once per session per page load.
   * ``null`` is allowed for the brief window before a session is bound;
   * the toast simply won't be deduped during that window.
   */
  sessionId: string | null;
  status: ChatStatus;
  hydratedMessages: UIMessage[] | undefined;
  isReconnectScheduled: boolean;
  /**
   * Whether the backend currently has an active SSE stream for this
   * session. Used to gate zombie-part recovery — if the backend is still
   * streaming we leave in-progress parts alone (resume will fill them
   * in); if it isn't, we finalise them so spinners stop and the user can
   * resend.
   */
  hasActiveStream: boolean;
  /**
   * True while the post-finish probe (`handleFinish` in `useCopilotStream`)
   * is still deciding whether the backend is starting a continuation turn.
   * Applying the force-hydrate in that window swaps every message id (AI-SDK
   * uuid → DB `-seq-N`), remounting the whole list and replaying the entrance
   * animation — the visible mid-conversation flash — only for the resume to
   * immediately take over. Hold the replace until the probe settles.
   */
  isFinishProbing: boolean;
  setMessages: (
    updater: UIMessage[] | ((prev: UIMessage[]) => UIMessage[]),
  ) => void;
}

/** Test hook: clear the per-session interrupted-toast ledger. */
export function _resetInterruptedToastLedgerForTests() {
  sessionsWithInterruptedToastShown.clear();
}

/**
 * After a stream ends, replace the in-memory AI SDK messages with the
 * definitive DB state, then keep length-gated top-ups working for later
 * pagination / sync events.
 *
 * **The tricky bit** (hence this being its own hook): `status` flips to
 * "ready" BEFORE the post-turn refetch completes — there's a ~500 ms delay
 * plus the DB round trip. If we force-hydrate immediately, `hydratedMessages`
 * is the STALE pre-turn snapshot and we'd drop any newly-persisted row
 * (mid-turn follow-up user rows, for example).
 *
 * Solution: when the stream ends, snapshot the `hydratedMessages` reference
 * that was current at that moment, and refuse to force-hydrate until React
 * Query swaps in a new reference. Once we see a fresh reference, replace
 * and clear the flag.
 *
 * **Zombie-part recovery**: if the DB's view of the last assistant message
 * has parts still in ``streaming`` / ``input-streaming`` /
 * ``input-available`` AND the backend confirms no active stream, resolve
 * them via ``resolveInterruptedMessage`` and surface a passive toast.
 * This covers the case where the user switched away mid-stream, the
 * backend crashed before finalising, and the user returned to a session
 * the UI would otherwise render with permanent spinners.
 */
export function useHydrateOnStreamEnd({
  sessionId,
  status,
  hydratedMessages,
  isReconnectScheduled,
  hasActiveStream,
  isFinishProbing,
  setMessages,
}: Args) {
  const prevStatusRef = useRef(status);
  const needsForceHydrateRef = useRef(false);
  const staleRefAtStreamEnd = useRef<typeof hydratedMessages | null>(null);
  // A stream that failed since the last replace may have been refused before
  // its send was saved, even when a retry ended cleanly after it.
  const streamFailedSinceReplaceRef = useRef(false);

  // Arm the force-hydrate flag the moment the stream transitions to idle.
  useEffect(() => {
    const wasActive =
      prevStatusRef.current === "streaming" ||
      prevStatusRef.current === "submitted";
    const isNowIdle = status === "ready" || status === "error";
    prevStatusRef.current = status;
    if (wasActive && isNowIdle) {
      needsForceHydrateRef.current = true;
      staleRefAtStreamEnd.current = hydratedMessages ?? null;
      if (status === "error") streamFailedSinceReplaceRef.current = true;
    }
  }, [status, hydratedMessages]);

  // Apply hydration when the right data shows up.
  useEffect(() => {
    if (!hydratedMessages || hydratedMessages.length === 0) return;
    if (status === "streaming" || status === "submitted") return;
    if (isReconnectScheduled) return;

    const deduped = deduplicateMessages(hydratedMessages);
    const needsZombieRecovery =
      !hasActiveStream &&
      hasInProgressAssistantParts(deduped[deduped.length - 1]);
    const finalized = needsZombieRecovery
      ? resolveInterruptedMessage(deduped)
      : deduped;

    // The stale-ref guard below holds back the force-hydrate apply until
    // React Query swaps in a fresh reference.  The interrupted-toast must
    // gate on the same condition: firing earlier would surface "previous
    // response was interrupted" against the pre-turn snapshot — which may
    // not actually have zombie parts once the refetch lands — confusing
    // the user with a toast for state they cannot see yet.
    const isStaleForceHydrateSnapshot =
      needsForceHydrateRef.current &&
      hydratedMessages === staleRefAtStreamEnd.current;

    if (
      needsZombieRecovery &&
      sessionId &&
      !isStaleForceHydrateSnapshot &&
      !sessionsWithInterruptedToastShown.has(sessionId)
    ) {
      sessionsWithInterruptedToastShown.add(sessionId);
      toast({
        title: "Previous response was interrupted",
        description:
          "The chat disconnected before the last response finished. Resend to try again.",
      });
    }

    // Hold ALL message replacement while the post-finish probe decides
    // whether a continuation turn is starting — replacing now would swap
    // every message id and remount the list mid-conversation. This gate is
    // deliberately wider than the `hasActiveStream` one below (which only
    // holds the force-hydrate): it also holds the length-gated top-up. The
    // interrupted toast above is NOT held — an interrupted turn must surface
    // immediately, not after the probe loop finishes.
    if (isFinishProbing) return;

    if (needsForceHydrateRef.current) {
      if (isStaleForceHydrateSnapshot) {
        // Still the pre-turn snapshot — wait for the refetch.
        return;
      }
      // The fresh session data shows the backend still has a live stream
      // (continuation turn dispatching, or a resume about to start). The
      // resume effect in `useCopilotStream` reconnects while the backend
      // reports an active stream, and a merely-stale flag clears on the next
      // session refetch — either way this effect re-fires and the replace
      // lands once the backend goes idle, so no timeout fallback is needed.
      if (hasActiveStream) return;
      const keepSends = !streamFailedSinceReplaceRef.current;
      setMessages((prev) =>
        replaceWithStored(prev, finalized, { keepStopped: true, keepSends }),
      );
      needsForceHydrateRef.current = false;
      staleRefAtStreamEnd.current = null;
      streamFailedSinceReplaceRef.current = false;
      return;
    }

    setMessages((prev) => {
      // Regular length-gated top-up (e.g. pagination brought in older
      // messages).
      if (!hasLaterStoredRow(prev, finalized)) {
        return prev.length >= finalized.length ? prev : finalized;
      }
      // Rows saved elsewhere replace the screen as a finished turn's do,
      // keeping older history and local sends. A stopped answer is not
      // re-attached: those rows came after the prompt it answered.
      return replaceWithStored(prev, finalized, {
        keepStopped: false,
        keepSends: true,
      });
    });
  }, [
    hydratedMessages,
    setMessages,
    status,
    isReconnectScheduled,
    hasActiveStream,
    isFinishProbing,
  ]);
}
