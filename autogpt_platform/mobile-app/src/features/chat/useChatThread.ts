import { Chat, useChat } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import { useRef, useState } from "react";
import { AppState } from "react-native";

import {
  cancelSession,
  chatKeys,
  getSession,
  type SessionDetail,
} from "@/lib/api/chat";
import { homeKeys } from "@/lib/api/home";
import { reviewKeys } from "@/lib/api/reviews";
import { SignedOutError } from "@/lib/auth/errors";
import { isSessionGone, queryClient, sessionGeneration, signOut } from "@/lib/session";
import { useMountEffect } from "@/lib/useMountEffect";

import { toUIMessages } from "./convertMessages";
import { takePendingFirstMessage } from "./pendingFirstMessage";
import { chatErrorMessage } from "./chatErrors";
import {
  isRecoverableChatError,
  lastMessageIsUser,
  messagesInWindow,
  turnLanded,
} from "./recovery";
import { createChatTransport } from "./transport";
import { useEarlierMessages } from "./useEarlierMessages";

const RECOVERY_DELAY_MS = 1500;
const MAX_RECOVERIES = 3;
// An answered card's turn starts on the server as the answer lands, or once
// the running turn ends; its stream can show up a beat later.
const FOLLOW_ATTEMPTS = 8;
const FOLLOW_INTERVAL_MS = 500;
// A sync holds its guard for a fetch; waiting on one spends no attempt, up to this many waits.
const FOLLOW_SYNC_WAITS = 20;
const STOP_FAILED_MESSAGE = "Couldn't stop Otto. Check your connection and try again.";

interface Args {
  sessionID: string;
  detail: SessionDetail;
  /** The detail came from the cache: shown at once, then checked with the server. */
  isCached: boolean;
  /** Once the chat's first message has gone out, from Home or from this screen. */
  onFirstSend?: () => void;
  /** Each time a message goes out from this phone. */
  onSent?: () => void;
  /** A reply streamed to its end on this screen. */
  onReplySeen?: () => void;
  /** A send started no turn: the server refused it on purpose (a usage limit,
   * no plan), or it failed and the server never took it. */
  onNoTurn?: () => void;
}

export function useChatThread({
  sessionID,
  detail,
  isCached,
  onFirstSend,
  onSent,
  onReplySeen,
  onNoTurn,
}: Args) {
  const [chat] = useState(
    () =>
      new Chat<UIMessage>({
        id: sessionID,
        messages: toUIMessages(sessionID, detail.messages, {
          activeTurnStartedAt: detail.active_stream?.started_at,
        }),
        transport: createChatTransport(sessionID),
        onFinish: ({ isError, isAbort, isDisconnect }) => {
          if (!isError) recoveries.current = 0;
          if (!isError && !isAbort && !isDisconnect) onReplySeen?.();
          void queryClient.invalidateQueries({ queryKey: chatKeys.sessions });
          // A finished turn can settle something Home lists as waiting.
          void queryClient.invalidateQueries({ queryKey: homeKeys.dashboard });
          // It can also have held a call for approval.
          void queryClient.invalidateQueries({ queryKey: reviewKeys.session(sessionID) });
          if (followPending.current) {
            followPending.current = false;
            void followServerTurn().catch(() => undefined);
          }
        },
        // A dead session goes back to Login instead of a stuck error line.
        onError: (chatError) => {
          if (chatError instanceof SignedOutError) void signOut();
          else if (isRecoverableChatError(chatError))
            void recover().catch(() => undefined);
          else onNoTurn?.();
        },
      }),
  );
  const { messages, status, error, setMessages } = useChat({
    chat,
    // The transport already paces the text; this only caps the redraws.
    throttle: 32,
  });
  const isSyncing = useRef(false);
  const isMounted = useRef(true);
  const recoveries = useRef(0);
  const followPending = useRef(false);
  const isFollowing = useRef(false);
  // Held from Stop until the server has stopped the turn: it drops any
  // message queued behind a cancelled one, so none may be sent meanwhile.
  const [isStopping, setIsStopping] = useState(false);
  const isStoppingRef = useRef(false);
  const [stopError, setStopError] = useState<string | null>(null);
  const isBusy = status === "submitted" || status === "streaming" || isStopping;
  const earlier = useEarlierMessages({
    sessionID,
    detail,
    chat,
    setMessages,
    isSyncingRef: isSyncing,
    isMountedRef: isMounted,
  });

  function isChatBusy() {
    return chat.status === "submitted" || chat.status === "streaming";
  }

  // The stream route replays a running turn from its first chunk, so the
  // local copy of that turn goes before resuming or its text shows twice.
  // Read straight from the API, then keep the copy for the next open.
  // Fetch first: if that fails, the live stream is left as it was.
  async function syncWithServer() {
    if (isSyncing.current) {
      earlier.deferUntilLoaded("sync");
      return;
    }
    isSyncing.current = true;
    let fresh: SessionDetail;
    const startedIn = sessionGeneration();
    try {
      fresh = await getSession(sessionID);
      if (!isMounted.current || startedIn !== sessionGeneration()) return;
      if (hasUnsentMessage(fresh)) {
        // Back online after a send that failed offline: no turn runs, so
        // nothing on the server will end what it started.
        if (chat.error && !isChatBusy()) onNoTurn?.();
        return;
      }
      queryClient.setQueryData(chatKeys.session(sessionID), fresh);
      await chat.stop();
      if (!isMounted.current) return;
      earlier.showServerMessages(fresh);
      chat.clearError();
    } finally {
      isSyncing.current = false;
    }
    if (fresh.active_stream && !isChatBusy()) await resumeTurn();
  }

  // A message the server never got lives only on the phone (its draft is
  // already cleared), so it and its error line stay rather than give way to
  // the server's older copy.
  function hasUnsentMessage(fresh: SessionDetail) {
    if (!chat.error && !isChatBusy()) return false;
    if (!lastMessageIsUser(chat.messages)) return false;
    const local = messagesInWindow(sessionID, chat.messages, fresh.oldest_sequence);
    return !turnLanded(fresh.messages, local, fresh.active_stream);
  }

  // resumeStream resolves once the replayed stream ends, or at once when the
  // turn already finished (the server answers 204). In that second case the
  // reply was left out of the hydrated messages, so load it. Callers release
  // `isSyncing` first; it is held here only for the fetch, so a send made
  // meanwhile is refused instead of wiped.
  async function resumeTurn() {
    if (!isMounted.current) return;
    await chat.resumeStream();
    if (!isMounted.current || isSyncing.current) return;
    if (isChatBusy() || !lastMessageIsUser(chat.messages)) return;
    isSyncing.current = true;
    try {
      const fresh = await getSession(sessionID);
      if (!isMounted.current || isChatBusy() || fresh.active_stream) return;
      earlier.showServerMessages(fresh);
    } finally {
      isSyncing.current = false;
    }
  }

  // A stream that drops in the foreground: if the turn reached the server,
  // show what it has and pick the stream up again.
  async function recover() {
    if (recoveries.current >= MAX_RECOVERIES) return;
    recoveries.current += 1;
    await new Promise((resolve) => setTimeout(resolve, RECOVERY_DELAY_MS));
    if (isSyncing.current && earlier.deferUntilLoaded("recover")) {
      recoveries.current -= 1;
      return;
    }
    if (!isMounted.current || isSyncing.current || isChatBusy()) return;
    isSyncing.current = true;
    let fresh: SessionDetail;
    try {
      fresh = await getSession(sessionID); // throws offline: the error line stays
      if (!isMounted.current || isChatBusy()) return;
      // Not taken, or taken but unanswered: keep the message and the error.
      // No turn runs, so nothing on the server will end what it started.
      const local = messagesInWindow(
        sessionID,
        chat.messages,
        fresh.oldest_sequence,
      );
      if (!turnLanded(fresh.messages, local, fresh.active_stream)) {
        onNoTurn?.();
        return;
      }
      earlier.showServerMessages(fresh);
      chat.clearError();
    } finally {
      isSyncing.current = false;
    }
    if (fresh.active_stream) await resumeTurn();
  }

  // An answered approval card starts the chat's next turn on the server; wait
  // for it, then show it and pick its stream up. A follow asked for while a
  // stream runs or another follow waits is queued, and runs once that is done.
  async function followServerTurn() {
    if (isChatBusy() || isFollowing.current) {
      followPending.current = true;
      return;
    }
    isFollowing.current = true;
    let isTurnFound = false;
    let hasFailed = false;
    try {
      isTurnFound = await waitForServerTurn();
    } catch {
      hasFailed = true;
    } finally {
      // Released before the turn streams, so an answer given during it queues.
      isFollowing.current = false;
    }
    if (isTurnFound && isMounted.current) {
      if (isChatBusy()) followPending.current = true;
      else await syncWithServer().catch(() => (hasFailed = true));
    }
    // A follow queued meanwhile runs now. Each answer queues at most one, so
    // a failed fetch retries once per answer, after a pause, never in a loop.
    if (followPending.current && isMounted.current && !isChatBusy()) {
      followPending.current = false;
      if (hasFailed) await new Promise((resolve) => setTimeout(resolve, FOLLOW_INTERVAL_MS));
      await followServerTurn();
    }
  }

  // True once the server's turn is there to show and nothing holds the sync
  // guard; false when this follow gave way to a stream, a history load (which
  // runs it again once loaded) or an unmount. Time spent behind another sync
  // costs no attempt: that sync may have read the session before the turn began.
  async function waitForServerTurn() {
    let attempts = 0;
    let syncWaits = 0;
    let isTurnThere = false;
    while (isMounted.current && syncWaits <= FOLLOW_SYNC_WAITS) {
      if (isChatBusy()) {
        followPending.current = true;
        return false;
      }
      if (isSyncing.current) {
        if (earlier.deferUntilLoaded("follow")) return false;
        syncWaits += 1;
      } else if (isTurnThere) {
        return true;
      } else {
        attempts += 1;
        const fresh = await getSession(sessionID);
        // A quick turn may be over already: the last try shows what landed.
        isTurnThere = Boolean(fresh.active_stream) || attempts >= FOLLOW_ATTEMPTS;
        if (isTurnThere && !isSyncing.current) return true;
        if (isTurnThere) continue;
      }
      await new Promise((resolve) => setTimeout(resolve, FOLLOW_INTERVAL_MS));
    }
    return false;
  }

  useMountEffect(() => {
    isMounted.current = true;
    const first = takePendingFirstMessage(sessionID);
    if (first) send(first.text, first.files);
    else if (isCached) void syncWithServer().catch(() => undefined);
    else if (detail.active_stream) void resumeTurn().catch(() => undefined);

    let wasBackgrounded = false;
    const subscription = AppState.addEventListener("change", (state) => {
      if (state === "background") wasBackgrounded = true;
      if (state !== "active" || !wasBackgrounded) return;
      wasBackgrounded = false;
      void syncWithServer().catch(() => undefined);
    });
    return () => {
      isMounted.current = false;
      subscription.remove();
      // Only the local stream: the turn keeps running on the server.
      void chat.stop();
      // The cached copy misses what happened here, so the next open checks it.
      void queryClient.invalidateQueries({
        queryKey: chatKeys.session(sessionID),
        refetchType: "none",
      });
    };
  });

  // True once the SDK has the message; it keeps it shown if the stream fails.
  function send(text: string, files: { id: string; name: string }[] = []) {
    if (isSyncing.current || isStoppingRef.current || isChatBusy()) return false;
    recoveries.current = 0;
    setStopError(null);
    // The ids ride to the server through the transport; the names stay for the bubble.
    const metadata = files.length
      ? {
          fileIDs: files.map((file) => file.id),
          fileNames: files.map((file) => file.name),
        }
      : undefined;
    const isFirst =
      !earlier.hasEarlier && !chat.messages.some((message) => message.role === "user");
    void chat.sendMessage({ text, metadata });
    onSent?.();
    if (isFirst) onFirstSend?.();
    return true;
  }

  function loadEarlier() {
    return earlier.loadEarlier({ follow: followServerTurn, sync: syncWithServer, recover });
  }

  async function stop() {
    if (isStoppingRef.current) return;
    isStoppingRef.current = true;
    setIsStopping(true);
    setStopError(null);
    let isStopped = false;
    try {
      await chat.stop();
      isStopped = (await cancelSession(sessionID)).cancelled;
    } catch (caught) {
      if (isSessionGone(caught)) void signOut();
    } finally {
      isStoppingRef.current = false;
      if (isMounted.current) setIsStopping(false);
    }
    if (isStopped || !isMounted.current) return;
    // The turn may still be running: say so, and pick its stream up again
    // so Stop is there to try once more.
    setStopError(STOP_FAILED_MESSAGE);
    void syncWithServer().catch(() => undefined);
  }

  return {
    messages,
    status,
    errorMessage: stopError ?? chatErrorMessage(error),
    isBusy,
    send,
    stop,
    hasEarlier: earlier.hasEarlier,
    isLoadingEarlier: earlier.isLoadingEarlier,
    loadEarlier,
    followServerTurn,
  };
}
