import { stashCopilotPrompt } from "@/services/copilot/prompt-handoff";
import type { ChatStatus, UIMessage } from "ai";
import { parseAsString, useQueryState } from "nuqs";
import { useState } from "react";
import { readOpeningMessage } from "./helpers";

interface Args {
  messages: UIMessage[];
  status: ChatStatus;
  onStop: () => Promise<unknown>;
}

export function useAutoRoutedChip({ messages, status, onStop }: Args) {
  const [, setSessionId] = useQueryState("sessionId", parseAsString);
  const [isKeeping, setIsKeeping] = useState(false);
  const opening = readOpeningMessage(messages);
  // Moving the chat back makes sense only before the user has carried on
  // with the expert.
  const canKeepWithOtto = opening.isOnlyMessage && opening.text.length > 0;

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
    void setSessionId(null);
  }

  return { canKeepWithOtto, isKeeping, keepWithOtto };
}
