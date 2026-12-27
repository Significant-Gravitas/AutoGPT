"use client";

import { createContext, useContext, type ReactNode } from "react";

interface ChatConnection {
  authProvider: string | null;
  credentialId: string | null;
}

// The connection an open chat runs on, or null for a chat not started yet,
// which runs on the one picked in the composer. Two contexts of plain strings
// rather than one of an object, which would be new on every streamed chunk and
// re-render the composer with it.
const AuthProviderContext = createContext<string | null>(null);
const CredentialIdContext = createContext<string | null>(null);

interface Props extends ChatConnection {
  children: ReactNode;
}

export function ChatConnectionProvider({
  authProvider,
  credentialId,
  children,
}: Props) {
  return (
    <AuthProviderContext.Provider value={authProvider}>
      <CredentialIdContext.Provider value={credentialId}>
        {children}
      </CredentialIdContext.Provider>
    </AuthProviderContext.Provider>
  );
}

export function useOpenChatConnection(): ChatConnection {
  return {
    authProvider: useContext(AuthProviderContext),
    credentialId: useContext(CredentialIdContext),
  };
}
