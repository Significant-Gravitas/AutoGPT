import { Chat } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import { create } from "zustand";
import { useConnectedProvidersStore } from "./connectedProvidersStore";
import { useCopilotStreamStore } from "./copilotStreamStore";
import {
  createCopilotTransport,
  type MutableValue,
} from "./copilotStreamTransport";
import { isRefusedSend } from "./copilotStreamErrorHandlers";
import { countAnswerTowardStarToast } from "./helpers/githubStarToast";
import type { CopilotLlmModel } from "./store";
import type { CopilotTenantScope } from "./helpers";

interface CopilotChatRuntime {
  chat: Chat<UIMessage>;
  copilotModelRef: MutableValue<CopilotLlmModel | undefined>;
  tenantScopeRef: MutableValue<CopilotTenantScope | undefined>;
  onFinish?: (args: {
    isDisconnect?: boolean;
    isAbort?: boolean;
  }) => void | Promise<void>;
  onError?: (error: Error) => void;
  onData?: (dataPart: { type: string; data?: unknown }) => void;
  /** A refusal that came while no page showed the chat. */
  missedRefusal?: Error;
}

interface CopilotChatRuntimeStore {
  sessionNeedsReload: Record<string, boolean>;
  markNeedsReload: (sessionId: string) => void;
  clearNeedsReload: (sessionId: string) => void;
  resetAll: () => void;
}

export const useCopilotChatRuntimeStore = create<CopilotChatRuntimeStore>(
  (set) => ({
    sessionNeedsReload: {},
    markNeedsReload(sessionId) {
      set((state) => ({
        sessionNeedsReload: {
          ...state.sessionNeedsReload,
          [sessionId]: true,
        },
      }));
    },
    clearNeedsReload(sessionId) {
      set((state) => {
        if (!state.sessionNeedsReload[sessionId]) return state;
        const sessionNeedsReload = { ...state.sessionNeedsReload };
        delete sessionNeedsReload[sessionId];
        return { sessionNeedsReload };
      });
    },
    resetAll() {
      set({ sessionNeedsReload: {} });
    },
  }),
);

const copilotChatRuntimes = new Map<string, CopilotChatRuntime>();

function markChatRuntimeDisconnected(sessionId: string) {
  useCopilotStreamStore.getState().clearSession(sessionId);
  useCopilotChatRuntimeStore.getState().markNeedsReload(sessionId);
}

function isTransientStreamDisconnect(error: Error) {
  const detail = error.message.toLowerCase();
  return (
    error.name === "TypeError" ||
    detail.includes("connection interrupted") ||
    detail.includes("network")
  );
}

export function getOrCreateCopilotChatRuntime(sessionId: string) {
  const existing = copilotChatRuntimes.get(sessionId);
  if (existing) return existing;

  const copilotModelRef: MutableValue<CopilotLlmModel | undefined> = {
    current: undefined,
  };
  const tenantScopeRef: MutableValue<CopilotTenantScope | undefined> = {
    current: undefined,
  };
  const callbacks: Pick<CopilotChatRuntime, "onFinish" | "onError" | "onData"> =
    {};
  const chat = new Chat<UIMessage>({
    id: sessionId,
    transport: createCopilotTransport({
      sessionId,
      copilotModelRef,
      tenantScopeRef,
    }),
    onFinish: (args) => {
      if (args.isDisconnect) {
        markChatRuntimeDisconnected(sessionId);
      }
      countAnswerTowardStarToast(args);
      return callbacks.onFinish?.(args);
    },
    onError: (error) => {
      if (isTransientStreamDisconnect(error)) {
        markChatRuntimeDisconnected(sessionId);
      }
      if (callbacks.onError) callbacks.onError(error);
      else if (isRefusedSend(error)) runtime.missedRefusal = error;
    },
    onData: (dataPart) => {
      callbacks.onData?.(dataPart);
    },
  });
  const runtime: CopilotChatRuntime = {
    chat,
    copilotModelRef,
    tenantScopeRef,
    get onData() {
      return callbacks.onData;
    },
    set onData(value: CopilotChatRuntime["onData"]) {
      callbacks.onData = value;
    },
    get onFinish() {
      return callbacks.onFinish;
    },
    set onFinish(value) {
      callbacks.onFinish = value;
    },
    get onError() {
      return callbacks.onError;
    },
    set onError(value) {
      callbacks.onError = value;
    },
  };

  copilotChatRuntimes.set(sessionId, runtime);
  return runtime;
}

type CopilotChatRuntimeCallbacks = Required<
  Pick<CopilotChatRuntime, "onFinish" | "onError" | "onData">
>;

export function setCopilotChatRuntimeModel(
  runtime: CopilotChatRuntime,
  model: CopilotLlmModel | undefined,
) {
  runtime.copilotModelRef.current = model;
}

export function setCopilotChatRuntimeTenantScope(
  runtime: CopilotChatRuntime,
  scope: CopilotTenantScope | undefined,
) {
  runtime.tenantScopeRef.current = scope;
}

export function attachCopilotChatRuntimeCallbacks(
  runtime: CopilotChatRuntime,
  callbacks: CopilotChatRuntimeCallbacks,
) {
  runtime.onFinish = callbacks.onFinish;
  runtime.onError = callbacks.onError;
  runtime.onData = callbacks.onData;
  const { missedRefusal } = runtime;
  if (!missedRefusal) return;
  runtime.missedRefusal = undefined;
  callbacks.onError(missedRefusal);
}

/** Leaves callbacks a newer mount attached in the meantime in place. */
export function detachCopilotChatRuntimeCallbacks(
  runtime: CopilotChatRuntime,
  callbacks: CopilotChatRuntimeCallbacks,
) {
  if (runtime.onFinish === callbacks.onFinish) {
    runtime.onFinish = undefined;
  }
  if (runtime.onData === callbacks.onData) {
    runtime.onData = undefined;
  }
  if (runtime.onError === callbacks.onError) {
    runtime.onError = undefined;
  }
}

export function markCopilotChatRuntimeHealthy(sessionId: string) {
  useCopilotChatRuntimeStore.getState().clearNeedsReload(sessionId);
}

export function shouldReloadCopilotChatRuntime(sessionId: string) {
  return !!useCopilotChatRuntimeStore.getState().sessionNeedsReload[sessionId];
}

/** The session's runtime, rebuilt first if a dropped stream flagged it. One
 *  call with a result, so a memo around it caches the reset with it. */
export function takeCopilotChatRuntime(sessionId: string) {
  if (shouldReloadCopilotChatRuntime(sessionId)) {
    resetCopilotChatRuntime(sessionId);
  }
  return getOrCreateCopilotChatRuntime(sessionId);
}

export function resetCopilotChatRuntime(sessionId: string) {
  copilotChatRuntimes.delete(sessionId);
  useCopilotStreamStore.getState().clearSession(sessionId);
  useConnectedProvidersStore.getState().clearSession(sessionId);
  useCopilotChatRuntimeStore.getState().clearNeedsReload(sessionId);
}

export function resetCopilotChatRegistry() {
  copilotChatRuntimes.clear();
  useCopilotChatRuntimeStore.getState().resetAll();
}
