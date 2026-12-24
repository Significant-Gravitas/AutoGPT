import { create } from "zustand";

/** What the user picked for a chat. `endpointId: null` means "back to the
 *  platform default", which the server stores as no endpoint. */
export interface LlmEndpointChoice {
  endpointId: string | null;
  model: string | null;
}

// A new chat has no session id until its first send creates one.
const NEW_CHAT = "";

interface LlmEndpointStore {
  /** Picks made in this tab, by session id. Only the selector writes here,
   *  so a chat nobody touched sends nothing and keeps what it has. */
  choices: Record<string, LlmEndpointChoice>;
  choose: (sessionId: string | null, choice: LlmEndpointChoice) => void;
  bindNewChatToSession: (sessionId: string) => void;
  /** Drop a chat's pick, so it sends nothing and keeps what it has. */
  discard: (sessionId: string | null) => void;
  /** Drop a pick left over from a new chat that was never sent. */
  clearNewChatChoice: () => void;
}

export const useLlmEndpointStore = create<LlmEndpointStore>((set) => ({
  choices: {},
  choose(sessionId, choice) {
    set((state) => ({
      choices: { ...state.choices, [sessionId ?? NEW_CHAT]: choice },
    }));
  },
  discard(sessionId) {
    const key = sessionId ?? NEW_CHAT;
    set((state) => {
      if (!(key in state.choices)) return state;
      const choices = { ...state.choices };
      delete choices[key];
      return { choices };
    });
  },
  bindNewChatToSession(sessionId) {
    set((state) => {
      const choice = state.choices[NEW_CHAT];
      if (!choice) return state;
      const choices = { ...state.choices, [sessionId]: choice };
      delete choices[NEW_CHAT];
      return { choices };
    });
  },
  clearNewChatChoice() {
    set((state) => {
      if (!(NEW_CHAT in state.choices)) return state;
      const choices = { ...state.choices };
      delete choices[NEW_CHAT];
      return { choices };
    });
  },
}));

export function useLlmEndpointChoice(sessionId: string | null) {
  return useLlmEndpointStore((state) => state.choices[sessionId ?? NEW_CHAT]);
}

export function getLlmEndpointChoice(sessionId: string | null) {
  return useLlmEndpointStore.getState().choices[sessionId ?? NEW_CHAT];
}
