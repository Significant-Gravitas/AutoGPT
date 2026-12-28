import { getV2GetPendingMessages } from "@/app/api/__generated__/endpoints/chat/chat";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { isTransientRequestError } from "@/lib/transient-errors";
import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import type { CopilotTenantScope } from "./helpers";
import type { UIMessage } from "ai";
import { useEffect, useInsertionEffect, useRef, useState } from "react";

import {
  makePromotedUserBubble,
  promotedBubbleId,
} from "./helpers/makePromotedBubble";
import { v4 as uuidv4 } from "uuid";
import { PENDING_DRAINED_PART_TYPE } from "./messageParts";

// Backstop only. Promotion is normally driven instantly by the backend's
// ``data-pending-drained`` SSE hint (see ``useMidTurnDrainPromotion``); this
// slow poll just catches a dropped hint so a chip can't get stuck mid-turn.
const MID_TURN_BACKSTOP_POLL_MS = 10_000;

type ChatStatus = "submitted" | "streaming" | "ready" | "error";

interface QueuedMessage {
  drainedBefore?: number;
  id: string;
  text: string;
}

type QueueUpdater = (prev: QueuedMessage[]) => QueuedMessage[];

type ScopeRef = { current: CopilotTenantScope | undefined };

interface Args {
  sessionTenantScope: CopilotTenantScope | undefined;
  sessionId: string | null;
  status: ChatStatus;
  messages: UIMessage[];
  setMessages?: (
    updater: UIMessage[] | ((prev: UIMessage[]) => UIMessage[]),
  ) => void;
  /** The stream runtime's promotion; its turn's drained rows stand in for the bubbles. */
  appendLocalUserRows?: (entries: readonly QueuedMessage[]) => void;
  /** Drained follow-ups the runtime has rendered; replaces counting drain hints. */
  drainedCount?: number;
}

type Promote = (drained: QueuedMessage[], flavour?: PromotionFlavour) => void;

/**
 * Owns the chip lifecycle: keep the local chip list in sync with Redis,
 * promote chips to user-bubbles when the backend drains (auto-continue or
 * mid-turn via the MCP wrapper), and surface the list + queue op to the
 * chat input.
 *
 * Each chip carries a frontend-only ``id`` so concurrent draining and
 * appending stays race-safe — the poll captures a stale snapshot of the
 * chip array, but the eventual state mutation drops chips by id rather
 * than by array slice, so a chip the user enqueues during the in-flight
 * poll cannot be silently overwritten.
 *
 * State machine:
 *
 *   ┌────────┐  user queues  ┌────────────┐  backend turn-start drain
 *   │ empty  │ ───────────▶  │  showing   │ ─────────────────────────┐
 *   └────────┘               │   chips    │                          │
 *        ▲                   └────────────┘                          │
 *        │                                                           │
 *        │            ┌──────────────────────────────────────────────┘
 *        │            │ 1. auto-continue chain: promote one bubble per chip
 *        │            │ 2. mid-turn poll sees count drop: promote drained chips
 *        └────────────┘ 3. stream ends, hydration takes over
 */
export function useCopilotPendingChips({
  sessionId: requestedSessionId,
  sessionTenantScope,
  status,
  messages,
  setMessages,
  appendLocalUserRows,
  drainedCount,
}: Args) {
  const scopeRef = useRef(sessionTenantScope);
  useInsertionEffect(() => {
    scopeRef.current = sessionTenantScope;
  });
  const sessionId = sessionTenantScope ? requestedSessionId : null;
  const promote: Promote = (drained, flavour) => {
    if (appendLocalUserRows) appendLocalUserRows(drained);
    else if (setMessages)
      promoteChipsToTrailingBubbles(setMessages, drained, flavour);
  };
  const [queue, setQueue] = useState<QueuedMessage[]>([]);
  // Stable string view for consumers that only need the texts. The compiler
  // caches it on `queue`, so downstream components don't re-render on
  // identity churn alone.
  const queuedMessages = queue.map((entry) => entry.text);
  // Live view of the strip for the peek effect, which needs the queue at the
  // moment it issues a GET without re-running on every enqueue.
  const queueRef = useRef(queue);
  useEffect(() => {
    queueRef.current = queue;
  }, [queue]);
  // Peeks overlap: Strict Mode mounts the peek effect twice, and two idle
  // edges can land within one round trip. Only the newest peek's answer is
  // applied, or an older one resolving later would rebase over fresher
  // server truth and double a buffered message in the strip.
  const latestPeekSeqRef = useRef(0);
  const stopsInFlightRef = useRef(0);

  usePeekOnBoundary({
    scopeRef,
    drainedCount,
    sessionId,
    status,
    queueRef,
    latestPeekSeqRef,
    stopsInFlightRef,
    promote,
    setQueue,
  });

  useAutoContinuePromotion({
    scopeRef,
    sessionId,
    status,
    messages,
    queue,
    promote,
    setQueue,
  });

  useMidTurnDrainPromotion({
    scopeRef,
    sessionId,
    status,
    drainHintCount: drainedCount ?? countPendingDrainedHints(messages),
    queue,
    promote,
    setQueue,
  });

  /** Returns the chip's id, for `unqueueMessage`. */
  function queueMessage(text: string) {
    // Options force uuid's getRandomValues path: crypto.randomUUID does not
    // exist on a plain-HTTP LAN origin.
    const id = uuidv4({});
    setQueue((prev) => [...prev, { id, text, drainedBefore: drainedCount }]);
    return id;
  }

  /**
   * Keeps buffer re-reads off the strip until the returned call drops what the
   * Stop discarded: a re-read mid-Stop can restore a follow-up its send then adds.
   */
  function holdForStop() {
    stopsInFlightRef.current += 1;
    return function settle(texts: readonly string[]) {
      stopsInFlightRef.current -= 1;
      latestPeekSeqRef.current += 1;
      setQueue((prev) => withoutTexts(prev, texts));
    };
  }

  /**
   * Takes back a chip whose message the backend did not accept, with the
   * bubble a drain may have promoted it to while the request was out.
   */
  function unqueueMessage(id: string) {
    setQueue((prev) => prev.filter((entry) => entry.id !== id));
    setMessages?.((prev) => {
      const kept = prev.filter((message) => !isPromotedBubbleFor(message, id));
      return kept.length === prev.length ? prev : kept;
    });
  }

  return { queuedMessages, queueMessage, unqueueMessage, holdForStop };
}

function withoutTexts(queue: QueuedMessage[], texts: readonly string[]) {
  const left = [...texts];
  return queue.filter((entry) => {
    const index = left.indexOf(entry.text);
    if (index === -1) return true;
    left.splice(index, 1);
    return false;
  });
}

// ── 1. Peek sync ───────────────────────────────────────────────────────
// Restore chips from Redis on session load + any time a turn ends (the
// backend may have drained; we reconcile with server truth).  Also
// re-peeks on `submitted → streaming` so turn-start drains reconcile
// without a separate effect — one edge-triggered peek covers both cases.

function usePeekOnBoundary({
  scopeRef,
  drainedCount,
  sessionId,
  status,
  queueRef,
  latestPeekSeqRef,
  stopsInFlightRef,
  promote,
  setQueue,
}: {
  scopeRef: ScopeRef;
  sessionId: string | null;
  status: ChatStatus;
  drainedCount?: number;
  queueRef: { current: QueuedMessage[] };
  latestPeekSeqRef: { current: number };
  stopsInFlightRef: { current: number };
  promote: Promote;
  setQueue: (updater: QueueUpdater) => void;
}) {
  const promoteRef = useRef(promote);
  const drainedCountRef = useRef(drainedCount);
  useInsertionEffect(() => {
    promoteRef.current = promote;
    drainedCountRef.current = drainedCount;
  });
  const prevSessionIdRef = useRef<string | null>(sessionId);
  const prevStatusRef = useRef<ChatStatus>(status);

  useEffect(() => {
    const prevStatus = prevStatusRef.current;
    const sessionChanged = prevSessionIdRef.current !== sessionId;
    prevSessionIdRef.current = sessionId;
    prevStatusRef.current = status;

    // Clear any stale chips from the previous session before the peek
    // resolves — otherwise the new session briefly shows the old session's
    // chips against its own messages.
    if (sessionChanged) setQueue(() => []);

    if (!sessionId) return;

    const isIdle = status === "ready" || status === "error";
    const turnStarting = prevStatus === "submitted" && status === "streaming";

    // Peek on: session-change, idle (covers both first-mount-in-idle and
    // becameIdle transitions), and turn-start drain.  One effect, three
    // edges — replaces the previous split between usePeekSync and the
    // auto-continue effect's duplicate turn-start peek.
    if (!sessionChanged && !isIdle && !turnStarting) return;

    // Capture sessionId at request time and compare to the live ref on
    // resolve.  Without this, a peek that resolves after the user
    // switched sessions could bleed old-session chips into the new
    // session.  We deliberately don't use a per-effect cancelled flag
    // here because this effect re-runs on every status change too, and
    // we don't want chip-appends in another effect to invalidate this
    // peek's result.
    const requestSessionId = sessionId;
    const peekSeq = ++latestPeekSeqRef.current;
    const drainedBefore = drainedCountRef.current;
    // Snapshot of chip ids known to be in-flight to the server at the
    // moment this GET is issued.  Anything NOT in this set when it
    // resolves was appended after the request — preserve it so a
    // concurrently-queued chip isn't wiped by the server's now-stale
    // truth.  Captured per request: a shared snapshot let a later peek
    // overwrite an earlier one's, and the earlier answer then dropped a
    // chip typed between the two as if the server already had it.
    const inFlightIds = new Set(
      (sessionChanged ? [] : queueRef.current).map((entry) => entry.id),
    );
    const peek = getV2GetPendingMessages(
      sessionId,
      pendingRequest(scopeRef.current),
    ).then((res) => {
      if (prevSessionIdRef.current !== requestSessionId) return;
      if (peekSeq !== latestPeekSeqRef.current) return;
      if (stopsInFlightRef.current > 0) return;
      if (res.status !== 200) return;
      // Turn-start drain path: when the backend has drained everything
      // it had at GET time, promote those drained entries to user
      // bubbles BEFORE removing them from local state.  Without the
      // promote step, the chips disappear from the chip-strip but the
      // bubble for each drained entry only shows up later via
      // hydration once the turn fully ends — leaving the user staring
      // at a streaming assistant that's responding to text they can no
      // longer see typed in the chat.  Entries appended after the GET
      // fired (during the React render between turn-start and the GET
      // resolving) survive untouched.
      if (turnStarting && !sessionChanged) {
        if (res.data.count === 0) {
          setQueue((current) => {
            const drained = current.filter((entry) =>
              inFlightIds.has(entry.id),
            );
            if (drained.length > 0) promoteRef.current(drained);
            return current.filter((entry) => !inFlightIds.has(entry.id));
          });
          return;
        }
        // The backend holds more than the strip knows about: a session-load
        // peek this one superseded would have restored them, and the
        // mid-turn polls only run once the strip is non-empty.  Prepend the
        // surplus (the buffer is FIFO, so the unknown ones are the oldest).
        // Local entries keep their ids: a turn-start drain hint can already
        // have a promotion in flight for them, and rebasing them to fresh
        // ids would leave that promotion's copy stuck in the strip.
        const unknownCount = res.data.count - inFlightIds.size;
        if (unknownCount > 0) {
          const restored = res.data.messages
            .slice(0, unknownCount)
            .map((text) => ({ id: uuidv4({}), text, drainedBefore }));
          setQueue((current) => [...restored, ...current]);
        }
        return;
      }
      // Session-load or idle-after-turn: rebase to server truth, then
      // re-attach any entries the user queued during the GET window
      // (they're not in inFlightIds because the snapshot was taken at
      // GET fire time).  Without this re-attach, an entry queued after
      // an "idle" transition but before the peek resolves silently
      // disappears.
      setQueue((current) => {
        const fromServer = res.data.messages.map((text) => ({
          id: uuidv4({}),
          text,
          drainedBefore,
        }));
        const queuedDuringWindow = current.filter(
          (entry) => !inFlightIds.has(entry.id),
        );
        return [...fromServer, ...queuedDuringWindow];
      });
    });
    void peek.catch(ignoreExpectedPeekFailure);
  }, [
    scopeRef,
    sessionId,
    status,
    queueRef,
    latestPeekSeqRef,
    stopsInFlightRef,
    setQueue,
  ]);
}

// A deleted chat, or another account's, answers 404: nothing is pending. A
// backend outage or a dropped connection ends the peek too, and the next
// boundary peeks again. The mutator reports each 5xx to Sentry by route; a
// network drop or an abort is left unreported on purpose. Any other failure
// is rethrown so it reaches Sentry.
function ignoreExpectedPeekFailure(error: unknown) {
  if (error instanceof ApiError && error.status === 404) return;
  if (isTransientRequestError(error)) return;
  throw error;
}

// ── 2. Auto-continue promotion ─────────────────────────────────────────
// When the backend auto-continues (a SECOND new assistant ID appears in
// the same stream chain), promote drained chips into user bubbles before
// that assistant — matching the DB's chronological order.
//
// Tracking model: remember the FIRST assistant id seen after
// `submitted → streaming` (that's Turn 1's opener).  Any later new
// assistant id in the same chain is the auto-continue.  Reset on every
// turn boundary.
//
// A new id is only a *cue* to reconcile, never proof of a drain: the
// backend emits `data-status` before `start`, so `useChat` parks the turn
// in a placeholder under its own id and then pushes the real message once
// `start` carries the server's id — the same "new assistant id" shape, with
// the follow-up still sitting in the buffer. Promoting on the cue alone
// drew the chip as a plain user bubble above the live tool chain (twice
// after a mid-turn reload, once per peek). The buffer re-read decides.

function useAutoContinuePromotion({
  scopeRef,
  sessionId,
  status,
  messages,
  queue,
  promote,
  setQueue,
}: {
  scopeRef: ScopeRef;
  sessionId: string | null;
  status: ChatStatus;
  messages: UIMessage[];
  queue: QueuedMessage[];
  promote: Promote;
  setQueue: (updater: QueueUpdater) => void;
}) {
  const promoteRef = useRef(promote);
  useInsertionEffect(() => {
    promoteRef.current = promote;
  });
  const prevStatusRef = useRef(status);
  // The opener is the first assistant id observed after a turn starts.
  // Any LATER assistant id in the same chain is the auto-continue.
  // Reset to null on every turn boundary (turn-start or becameIdle) so
  // the next chain starts fresh.
  const openerAssistantIdRef = useRef<string | null>(null);
  const latestSessionIdRef = useRef<string | null>(sessionId);
  useEffect(() => {
    latestSessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    const prevStatus = prevStatusRef.current;
    prevStatusRef.current = status;

    const turnStarting = prevStatus === "submitted" && status === "streaming";
    const becameIdle =
      (prevStatus === "streaming" || prevStatus === "submitted") &&
      (status === "ready" || status === "error");
    if (turnStarting || becameIdle) {
      openerAssistantIdRef.current = null;
    }

    if (!sessionId) return;
    const isActive = status === "streaming" || status === "submitted";
    if (!isActive) return;

    const assistantIds = messages
      .filter((m) => m.role === "assistant")
      .map((m) => m.id);
    if (assistantIds.length === 0) return;

    const latest = assistantIds[assistantIds.length - 1];
    // First assistant id of this chain — it's Turn 1's opener.
    if (openerAssistantIdRef.current === null) {
      openerAssistantIdRef.current = latest;
      return;
    }
    // Same id as opener — no new assistant yet, wait.
    if (latest === openerAssistantIdRef.current) return;
    // A different id: reconcile once against the buffer, then treat this
    // id as the current opener so later deltas into it stay quiet.
    openerAssistantIdRef.current = latest;
    if (queue.length === 0) return;

    const requestSessionId = sessionId;
    const isCurrentSession = () =>
      latestSessionIdRef.current === requestSessionId;
    void pollBackendAndPromote(
      scopeRef,
      sessionId,
      queue,
      (drained) => promoteRef.current(drained, "auto-continue"),
      setQueue,
      isCurrentSession,
    );
  }, [messages, status, sessionId, queue, setQueue, scopeRef]);
}

type PromotionFlavour = Parameters<typeof makePromotedUserBubble>[1];

const PROMOTION_FLAVOURS: PromotionFlavour[] = ["auto-continue", "midturn"];

/**
 * Splice promoted user bubbles for *drained* in just before the trailing
 * streaming assistant message, so AI SDK's streaming continues into the
 * right slot.  Every promotion path funnels through here: the turn-start
 * drain in ``usePeekOnBoundary`` (the backend drained chips before the
 * first peek resolved, and the bubble would otherwise only appear via
 * hydration after the turn ends), the auto-continue reconciliation, and
 * the mid-turn hint / backstop poll.
 *
 * An entry that already has a bubble under *either* flavour is skipped.
 * Two reconciliations of the same chip can be in flight at once — a new
 * assistant id and a drain hint (or the backstop) each issue their own
 * GET — and both see the drained buffer; keyed on the exact id, each
 * flavour would store its own copy and the transcript would draw the
 * follow-up twice.
 */
function promoteChipsToTrailingBubbles(
  setMessages: (updater: (prev: UIMessage[]) => UIMessage[]) => void,
  drained: QueuedMessage[],
  flavour: PromotionFlavour = "midturn",
): void {
  setMessages((prev) => {
    const newBubbles = drained
      .filter((entry) => !prev.some((m) => isPromotedBubbleFor(m, entry.id)))
      .map((entry) =>
        makePromotedUserBubble(entry.text, flavour, bubbleIdFor(entry.id)),
      );
    if (newBubbles.length === 0) return prev;
    const lastIdx = prev.length - 1;
    if (lastIdx >= 0 && prev[lastIdx].role === "assistant") {
      return [...prev.slice(0, lastIdx), ...newBubbles, prev[lastIdx]];
    }
    return [...prev, ...newBubbles];
  });
}

// One stable bubble id per queued message, shared between auto-continue
// and mid-turn promotion paths.  Without this, a poll resolving after
// auto-continue already promoted the same entry would render the bubble
// twice (different ids → dedup misses).
function bubbleIdFor(entryId: string): string {
  return `pending-chip-${entryId}`;
}

// Whether *message* is the promoted bubble for the chip *entryId*, whichever
// path promoted it.  The queue id is the chip's identity; the flavour prefix
// only records which path got there first.  Repeated user messages carry
// distinct queue ids, so they still each get a bubble.
function isPromotedBubbleFor(message: UIMessage, entryId: string): boolean {
  const suffix = bubbleIdFor(entryId);
  return PROMOTION_FLAVOURS.some(
    (flavour) => message.id === promotedBubbleId(flavour, suffix),
  );
}

// ── 3. Mid-turn drain promotion ────────────────────────────────────────
// The executor drains the buffer at a tool boundary while the turn is
// still streaming.  It now pushes a ``data-pending-drained`` SSE hint at
// drain time, so the fast path promotes chips the instant the hint lands.
// A slow backstop poll covers a dropped hint so a chip can't get stuck.
//
// Both paths funnel through the same ``pollBackendAndPromote`` (the GET
// stays the source of truth: it re-reads the authoritative buffer count
// and promotes only the difference).  Promotion dedupes bubbles by a
// stable id, so the hint and the poll firing for the same drain is a
// harmless no-op rather than a double-render.

function useMidTurnDrainPromotion({
  scopeRef,
  sessionId,
  status,
  drainHintCount,
  queue,
  promote,
  setQueue,
}: {
  scopeRef: ScopeRef;
  sessionId: string | null;
  status: ChatStatus;
  drainHintCount: number;
  queue: QueuedMessage[];
  promote: Promote;
  setQueue: (updater: QueueUpdater) => void;
}) {
  const promoteRef = useRef(promote);
  useInsertionEffect(() => {
    promoteRef.current = promote;
  });
  // Live ref tracks the latest sessionId so a poll captured at request
  // time can detect a session switch on resolve.  A cancellation flag
  // would also fire on enqueue (this effect re-runs on every queue
  // change), wrongly aborting an in-flight poll for the same session —
  // the sessionId comparison only invalidates on actual session changes.
  const latestSessionIdRef = useRef<string | null>(sessionId);
  useEffect(() => {
    latestSessionIdRef.current = sessionId;
  }, [sessionId]);

  // Fast path: promote the moment the backend signals a drain.  We count
  // ``data-pending-drained`` parts across messages and react to the count
  // increasing — replays (AI SDK resume re-emits the parts) leave the
  // count unchanged on a stable render, and the GET re-read keeps a
  // replayed hint idempotent regardless.
  // Baseline is tracked per session: on a session switch the old session's
  // chips can still be in `queue` for the current commit, so a higher hint
  // count in the new session must not promote stale chips into the new chat.
  // Re-baseline (and bail) when sessionId changes before comparing counts.
  const prevHintStateRef = useRef({ sessionId, count: drainHintCount });
  useEffect(() => {
    if (prevHintStateRef.current.sessionId !== sessionId) {
      prevHintStateRef.current = { sessionId, count: drainHintCount };
      return;
    }

    const isActive = status === "streaming" || status === "submitted";
    if (!sessionId || !isActive || queue.length === 0) {
      prevHintStateRef.current = { sessionId, count: drainHintCount };
      return;
    }
    if (drainHintCount <= prevHintStateRef.current.count) return;
    prevHintStateRef.current = { sessionId, count: drainHintCount };

    const requestSessionId = sessionId;
    const isCurrentSession = () =>
      latestSessionIdRef.current === requestSessionId;
    void pollBackendAndPromote(
      scopeRef,
      sessionId,
      queue,
      (drained) => promoteRef.current(drained),
      setQueue,
      isCurrentSession,
    );
  }, [drainHintCount, sessionId, status, queue, setQueue, scopeRef]);

  // Backstop: a slow poll that catches a dropped hint.
  useEffect(() => {
    if (!sessionId) return;
    const isActive = status === "streaming" || status === "submitted";
    if (!isActive || queue.length === 0) return;

    const requestSessionId = sessionId;
    const isCurrentSession = () =>
      latestSessionIdRef.current === requestSessionId;
    const interval = setInterval(() => {
      void pollBackendAndPromote(
        scopeRef,
        sessionId,
        queue,
        (drained) => promoteRef.current(drained),
        setQueue,
        isCurrentSession,
      );
    }, MID_TURN_BACKSTOP_POLL_MS);
    return () => clearInterval(interval);
  }, [sessionId, status, queue, setQueue, scopeRef]);
}

// Count ``data-pending-drained`` hint parts the backend emits at each
// mid-turn drain.  A rising count across renders means a fresh drain the
// fast path should react to.
function countPendingDrainedHints(messages: UIMessage[]): number {
  let count = 0;
  for (const message of messages) {
    for (const part of message.parts) {
      if (part.type === PENDING_DRAINED_PART_TYPE) count++;
    }
  }
  return count;
}

async function pollBackendAndPromote(
  scopeRef: ScopeRef,
  sessionId: string,
  snapshotQueue: QueuedMessage[],
  promote: (drained: QueuedMessage[]) => void,
  setQueue: (updater: QueueUpdater) => void,
  isCurrentSession: () => boolean,
): Promise<void> {
  let backendCount: number;
  try {
    const res = await getV2GetPendingMessages(
      sessionId,
      pendingRequest(scopeRef.current),
    );
    if (res.status !== 200) return;
    backendCount = res.data.count;
  } catch {
    return; // harmless; next tick or hydration will reconcile
  }
  // Bail if the user switched sessions while the GET was in flight —
  // promoting these entries to messages for a different session would
  // leak old-session bubbles into the new session.
  if (!isCurrentSession()) return;
  if (snapshotQueue.length === 0) return;
  if (backendCount >= snapshotQueue.length) return;

  const drainedCount = snapshotQueue.length - backendCount;
  const drained = snapshotQueue.slice(0, drainedCount);
  const drainedIds = new Set(drained.map((entry) => entry.id));

  // Every drained chip becomes a fallback bubble, whether or not the
  // ``data-pending-drained`` hint carried its text. A backend that ships the
  // text lets the transcript draw the bubble at the drain point instead
  // (``splitMessagesAtDrainHints``), and the render-time split then drops
  // the fallback row it matches — so deciding here from the transcript's
  // hints is unnecessary, and unsafe: the poll cannot tell which hint was
  // this drain's, so an earlier drain's text would suppress a later chip
  // with the same words (count-only hint, dropped hint) and lose its bubble.
  //
  // Why not simply append the bubble? ``useChat`` streams every SSE delta
  // into ``messages[-1]``; pushing the user bubble onto the tail makes
  // ``[-1]`` the user bubble and every subsequent chunk lands in the wrong
  // slot (silently) until a page refresh. Inserting before the assistant
  // keeps the stream flowing, at the cost of showing a count-only follow-up
  // above the work that preceded it until ``useHydrateOnStreamEnd`` snaps
  // the list to the DB order at the end of the turn.
  promote(drained);
  // Drop only the drained entries by id; entries appended after the
  // snapshot survive the in-flight poll race.
  setQueue((current) => current.filter((entry) => !drainedIds.has(entry.id)));
}

function pendingRequest(scope: CopilotTenantScope | undefined): RequestInit {
  if (!scope) throw new Error("Conversation scope is not ready");
  return {
    headers: {
      [ORG_HEADER_NAME]: scope.organizationId ?? "",
      [TEAM_HEADER_NAME]: scope.teamId ?? "",
    },
  };
}
