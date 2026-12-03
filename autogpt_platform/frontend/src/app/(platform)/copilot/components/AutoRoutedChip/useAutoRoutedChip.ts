import { stashCopilotPrompt } from "@/services/copilot/prompt-handoff";
import type { ChatStatus, UIMessage } from "ai";
import { parseAsString, useQueryStates } from "nuqs";
import { useState } from "react";
import { readOpeningMessage } from "./helpers";

interface Args {
  messages: UIMessage[];
  /** Older messages exist that this page has not loaded. */
  hasMoreMessages: boolean;
  status: ChatStatus;
  onStop: () => Promise<unknown>;
}

export function useAutoRoutedChip({
  messages,
  hasMoreMessages,
  status,
  onStop,
}: Args) {
  const [, setChatParams] = useQueryStates({
    sessionId: parseAsString,
    expertId: parseAsString,
  });
  const [isKeeping, setIsKeeping] = useState(false);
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
    if (status === "streaming" || status === "submitted") {
      await onStop().catch(() => null);
    }
    // The new chat's host sends the stashed message, unrouted.
    stashCopilotPrompt({ prompt: opening.text, autosubmit: true });
    // A chat reached from the expert's own link carries their id; the new
    // chat is Otto's.
    void setChatParams({ sessionId: null, expertId: null });
  }

  return { canKeepWithOtto, isKeeping, keepWithOtto };
}
