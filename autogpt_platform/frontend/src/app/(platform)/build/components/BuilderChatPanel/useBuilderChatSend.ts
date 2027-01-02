import { queueFollowUpMessage } from "@/app/(platform)/copilot/helpers/queueFollowUpMessage";
import {
  hasAttachments,
  type OutgoingMessage,
} from "@/app/(platform)/copilot/helpers/sendWithAttachments";
import {
  buildStoredAttachmentParts,
  type WorkspaceAttachment,
} from "@/app/(platform)/copilot/helpers/workspaceAttachments";
import type { SendInput } from "@/app/(platform)/copilot/stream/turnRuntime";
import { useCopilotPendingChips } from "@/app/(platform)/copilot/useCopilotPendingChips";
import { returnMessage } from "@/app/(platform)/copilot/returnedMessages";
import { useSettleGate } from "@/app/(platform)/copilot/useSettleGate";
import * as Sentry from "@sentry/nextjs";
import type { ChatStatus } from "ai";
import { useEffect, useInsertionEffect, useRef } from "react";
import { isQueueRefusal } from "./helpers";
import { useAttachmentSend, type KeptIn } from "./useAttachmentSend";
import {
  chatShownUnder,
  noteFailedSetAside,
  noteSetAside,
  returnFailedFollowUp,
  returnLeftBehind,
  useHeldFollowUps,
  type HeldFollowUp,
} from "./useHeldFollowUps";

type ChipArgs = Parameters<typeof useCopilotPendingChips>[0];

interface Args {
  sessionId: string | null;
  tenantScope?: Parameters<typeof queueFollowUpMessage>[2];
  status: ChatStatus;
  isReconnecting: boolean;
  isFinishProbing: boolean;
  messages: ChipArgs["messages"];
  setMessages: NonNullable<ChipArgs["setMessages"]>;
  sendMessage: (message: SendInput) => unknown;
  /** Where a held follow-up's copy waits (see `useHeldFollowUps`). Omitted,
   *  it is the session; null keeps copies under their own session, and no
   *  chat takes them back when it opens. */
  heldKey?: string | null;
  /** The toast's reason when the panel moves to another chat before a held
   *  follow-up went out; null shows none. */
  setAsideReason?: string | null;
}

/**
 * Sends a message, or queues it behind the turn in flight. A follow-up the
 * backend refuses to queue (its turn has already ended) is held, shown as a
 * queued chip, and goes out as a new turn once this panel has finished
 * drawing the previous answer.
 */
export function useBuilderChatSend({
  sessionId,
  tenantScope,
  status,
  isReconnecting,
  isFinishProbing,
  messages,
  setMessages,
  sendMessage,
  heldKey = sessionId,
  setAsideReason = "You opened another workflow before it went out.",
}: Args) {
  // Refs, not props: a follow-up that waited for the settle must see a turn
  // another held follow-up dispatched in the same settle, and the workflow
  // the panel shows now rather than the one it was typed on.
  const isInFlight = status === "streaming" || status === "submitted";
  const isInFlightRef = useRef(isInFlight);
  const sessionIdRef = useRef(sessionId);
  useInsertionEffect(() => {
    isInFlightRef.current = isInFlight;
    sessionIdRef.current = sessionId;
  });
  const isMountedRef = useRef(true);
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);
  // The server's turn can end before the screen does: the smoothing
  // transform paces text out word by word, and the post-finish probe may
  // still turn into a reconnect. Sending while this stream is live cuts the
  // answer off mid-sentence. Scoped to the session, because opening another
  // workflow swaps it without remounting this hook.
  const { waitUntilSettled, markUnsettled } = useSettleGate(
    !isInFlight && !isFinishProbing && !isReconnecting,
    sessionId,
  );
  const chips = useCopilotPendingChips({
    sessionTenantScope: tenantScope,
    sessionId,
    status,
    messages,
    setMessages,
  });
  const held = useHeldFollowUps(sessionId, heldKey);
  const { pendingSend, sendFiles } = useAttachmentSend({
    sessionId,
    tenantScope,
    waitForTurn,
    dispatch: dispatchIfFree,
    isShown,
    setAside: keepForItsChat,
    leftReason: setAsideReason ?? "You left the chat before it went out.",
  });

  async function onSend(
    message: string,
    files: File[] = [],
    workspaceFiles: WorkspaceAttachment[] = [],
  ) {
    const text = message.trim();
    if (!sessionId) return;
    const outgoing: OutgoingMessage = {
      text,
      files,
      parts: buildStoredAttachmentParts(workspaceFiles),
    };
    if (hasAttachments(outgoing)) {
      await sendFiles(sessionId, outgoing);
      return;
    }
    if (!text) return;
    if (!isInFlightRef.current) {
      dispatch({ text });
      return;
    }
    try {
      if (await queueBehindTurn(sessionId, text)) return;
    } catch (error) {
      Sentry.captureException(error);
      // The composer restores the draft and shows the one toast for it.
      throw error;
    }
    const movedOnTo = chatSinceUnderSameKey(sessionId);
    if (movedOnTo) {
      returnLeftBehind(movedOnTo, text);
      return;
    }
    // Not awaited: the composer keeps Enter and the queue button locked
    // until this resolves, and the wait can last as long as the answer.
    void sendOnceSettled(held.hold(sessionId, text));
  }

  /**
   * The refusal came back after another chat under the same `heldKey` opened,
   * in this panel or in one mounted since this one went away. That chat took
   * what was waiting for it when it opened, so a copy stored now would wait
   * for yet another chat.
   */
  function chatSinceUnderSameKey(forSessionId: string) {
    const shown = heldKey === null ? undefined : chatShownUnder(heldKey);
    return shown === forSessionId ? undefined : shown;
  }

  async function waitForTurn(forSessionId: string) {
    while (sessionIdRef.current === forSessionId) {
      if (!(await waitUntilSettled())) return false;
      // Another follow-up can have started a turn in this same settle.
      if (!isInFlightRef.current) return sessionIdRef.current === forSessionId;
    }
    return false;
  }

  /** Under its `heldKey` until a chat there opens, or in the composer of the
   *  one that has opened since. */
  function keepForItsChat(forSessionId: string, text: string): KeptIn {
    if (heldKey === null) return "nowhere";
    const shown = chatShownUnder(heldKey);
    if (shown) {
      returnMessage(shown, { text, attachments: [] });
      return "composer";
    }
    held.setAside(held.hold(forSessionId, text));
    return heldKey === forSessionId ? "its-chat" : "next-chat";
  }

  /**
   * Resolves false, with its chip taken down again, when the backend refused
   * it because its turn had already ended. The chip goes up before the
   * request, so a peek that answers first counts it rather than restoring
   * the message under a second chip.
   */
  async function queueBehindTurn(forSessionId: string, text: string) {
    const chipId = chips.queueMessage(text);
    try {
      await queueFollowUpMessage(forSessionId, text, tenantScope);
      return true;
    } catch (error) {
      chips.unqueueMessage(chipId);
      if (isQueueRefusal(error)) return false;
      throw error;
    }
  }

  /**
   * Sends a held follow-up as a new turn once this panel's stream settles.
   * If the panel unmounts or moves to another workflow first, its stored copy
   * goes back to the composer the next time a chat under its `heldKey` opens
   * (its own, by default): the composer on screen belongs to another chat,
   * where a quick Enter would send it to the wrong workflow.
   */
  async function sendOnceSettled(followUp: HeldFollowUp) {
    for (;;) {
      const isSettled =
        sessionIdRef.current === followUp.sessionId &&
        (await waitUntilSettled());
      if (sessionIdRef.current !== followUp.sessionId) {
        held.setAside(followUp);
        if (setAsideReason) noteSetAside(setAsideReason);
        return;
      }
      if (!isSettled) return;
      if (!isInFlightRef.current) {
        held.release(followUp);
        dispatch({ text: followUp.text });
        return;
      }
      // Another held follow-up started a turn in this same settle.
      if (await queueHeldBehindTurn(followUp)) return;
    }
  }

  /** Resolves false when the backend refused it again. */
  async function queueHeldBehindTurn(followUp: HeldFollowUp) {
    held.setQueuing(followUp, true);
    try {
      if (!(await queueBehindTurn(followUp.sessionId, followUp.text))) {
        held.setQueuing(followUp, false);
        return false;
      }
      held.release(followUp);
    } catch (error) {
      Sentry.captureException(error);
      if (isShown(followUp.sessionId)) {
        held.release(followUp);
        returnFailedFollowUp(followUp.sessionId, followUp.text, error);
      } else {
        held.setAside(followUp);
        noteFailedSetAside(error);
      }
    }
    return true;
  }

  function isShown(forSessionId: string) {
    return isMountedRef.current && sessionIdRef.current === forSessionId;
  }

  function dispatchIfFree(forSessionId: string, input: SendInput) {
    if (!isShown(forSessionId) || isInFlightRef.current) return false;
    dispatch(input);
    return true;
  }

  function dispatch(input: SendInput) {
    isInFlightRef.current = true;
    markUnsettled();
    sendMessage(input);
  }

  return {
    onSend,
    pendingSend,
    queuedMessages:
      held.texts.length > 0
        ? [...chips.queuedMessages, ...held.texts]
        : chips.queuedMessages,
  };
}
