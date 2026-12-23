import { useEffect } from "react";
import { create } from "zustand";

interface ShownChat {
  sessionId: string;
  /** The chat's own organization, once the server has opened the chat. */
  organizationId: string | null;
  /** The server wouldn't open it, or couldn't be asked. */
  isUnavailable: boolean;
}

interface ShownChatState {
  chat: ShownChat | null;
}

/** The chat on screen, for what sits outside the chat page (the paywall). */
export const useShownChatStore = create<ShownChatState>(() => ({
  chat: null,
}));

interface Args extends Omit<ShownChat, "sessionId"> {
  sessionId: string | null;
}

export function useShareShownChat({
  sessionId,
  organizationId,
  isUnavailable,
}: Args) {
  useEffect(() => {
    useShownChatStore.setState({
      chat: sessionId ? { sessionId, organizationId, isUnavailable } : null,
    });
  }, [sessionId, organizationId, isUnavailable]);
  useEffect(() => () => useShownChatStore.setState({ chat: null }), []);
}
