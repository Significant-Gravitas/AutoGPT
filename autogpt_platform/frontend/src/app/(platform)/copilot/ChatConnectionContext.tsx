"use client";

import { createContext, useContext, type ReactNode } from "react";

// The connection an open chat runs on, or null for a chat not started yet,
// which runs on the one picked in the composer.
const ChatConnectionContext = createContext<string | null>(null);

interface Props {
  authProvider: string | null;
  children: ReactNode;
}

export function ChatConnectionProvider({ authProvider, children }: Props) {
  return (
    <ChatConnectionContext.Provider value={authProvider}>
      {children}
    </ChatConnectionContext.Provider>
  );
}

export function useChatConnectionProvider() {
  return useContext(ChatConnectionContext);
}
