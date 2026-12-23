"use client";

import { createContext, useContext, type ReactNode } from "react";

interface ChatConnection {
  authProvider: string | null;
  credentialId: string | null;
}

// The connection an open chat runs on, or null for a chat not started yet,
// which runs on the one picked in the composer.
const ChatConnectionContext = createContext<ChatConnection>({
  authProvider: null,
  credentialId: null,
});

interface Props extends ChatConnection {
  children: ReactNode;
}

export function ChatConnectionProvider({
  authProvider,
  credentialId,
  children,
}: Props) {
  return (
    <ChatConnectionContext.Provider value={{ authProvider, credentialId }}>
      {children}
    </ChatConnectionContext.Provider>
  );
}

export function useOpenChatConnection() {
  return useContext(ChatConnectionContext);
}
