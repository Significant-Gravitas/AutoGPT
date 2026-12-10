import type { UIMessage } from "ai";
import { parseAsString, useQueryStates } from "nuqs";
import { useEffect, useRef, useState } from "react";
import { useCopilotUIStore } from "../../store";
import { readOpeningMessage } from "./helpers";

interface Args {
  messages: UIMessage[];
  /** Older messages exist that this page has not loaded. */
  hasMoreMessages: boolean;
  /** The expert may still be working: streaming here, reconnecting to a
   *  turn, or a turn the server reports as running. */
  isExpertWorking: boolean;
  onStop: () => Promise<unknown>;
}

export function useAutoRoutedChip({
  messages,
  hasMoreMessages,
  isExpertWorking,
  onStop,
}: Args) {
  const [, setChatParams] = useQueryStates({
    sessionId: parseAsString,
    expertId: parseAsString,
  });
  const [isKeeping, setIsKeeping] = useState(false);
  // This host is keyed by its chat, so switching chats unmounts it. A move
  // still waiting on the stop then belongs to a chat the user has left.
  const isMountedRef = useRef(true);
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);
  const opening = readOpeningMessage(messages);
  // Moving the chat back makes sense only before the user has carried on
  // with the expert, which an unloaded older page could hide.
  const canKeepWithOtto =
    !hasMoreMessages && opening.isOnlyMessage && opening.text.length > 0;

  async function keepWithOtto() {
    if (!canKeepWithOtto || isKeeping) return;
    setIsKeeping(true);
    // The expert's reply is no longer wanted; stop paying for it. A failed
    // stop still moves the message, and says so itself.
    if (isExpertWorking) await onStop().catch(() => null);
    if (!isMountedRef.current) return;
    // The new chat's host sends it, unrouted; this host never reads it.
    useCopilotUIStore.getState().setKeepWithOttoMessage(opening.text);
    // A chat reached from the expert's own link carries their id; the new
    // chat is Otto's.
    void setChatParams({ sessionId: null, expertId: null });
  }

  return { canKeepWithOtto, isKeeping, keepWithOtto };
}
