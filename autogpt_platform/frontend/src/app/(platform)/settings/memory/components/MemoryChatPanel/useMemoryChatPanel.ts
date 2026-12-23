import { useBuilderChatSend } from "@/app/(platform)/build/components/BuilderChatPanel/useBuilderChatSend";
import { convertChatSessionMessagesToUiMessages } from "@/app/(platform)/copilot/helpers/convertChatSessionToUiMessages";
import { useCopilotStream } from "@/app/(platform)/copilot/useCopilotStream";
import {
  useGetV2GetSession,
  usePostV2CreateSession,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { ImpersonationState } from "@/lib/impersonation";
import * as Sentry from "@sentry/nextjs";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  MEMORY_CHAT_PROMPTS,
  memoryChatHeldKey,
  type MemoryChatSeed,
} from "../../helpers";

type UiMessages = UIMessage<unknown, UIDataTypes, UITools>[];

interface Args {
  scopeExpertID: string | null;
}

interface MemoryChatSession {
  id: string;
  /** Set with the id, so it always names the account and memory this session
   *  is about. Null without a signed-in user: copies then wait under the
   *  session, which no other account can open. */
  heldKey: string | null;
}

/**
 * In-pane memory chat, modeled on the builder's chat panel: reuses the
 * copilot chat primitives against a session created here. Every open
 * starts a fresh session for the current scope and auto-sends the seed
 * prompt ("summary" or "forget") as its first message.
 */
export function useMemoryChatPanel({ scopeExpertID }: Args) {
  const viewerID = useAuthStore((state) => state.user?.id ?? null);
  const [isOpen, setIsOpen] = useState(false);
  const [session, setSession] = useState<MemoryChatSession | null>(null);
  const sessionId = session?.id ?? null;
  const [startError, setStartError] = useState(false);
  const pendingPromptRef = useRef<string | null>(null);
  // Session-create lock, keyed by scope generation: a stale in-flight create
  // for a previous scope must not block the new scope's first open.
  const openingGenRef = useRef<number | null>(null);
  const lastSeedRef = useRef<MemoryChatSeed | null>(null);

  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const isLoaded = useOrgTeamStore(isWorkspaceOpen);
  const request = getTenantRequestInit(organizationID, null, isLoaded);
  const { mutateAsync: createSession } = usePostV2CreateSession({ request });

  const sessionQuery = useGetV2GetSession(sessionId ?? "", undefined, {
    request,
    query: {
      enabled: isLoaded && !!sessionId,
      staleTime: Infinity,
      refetchOnWindowFocus: false,
      refetchOnMount: true,
    },
  });
  const activeStream =
    sessionQuery.data?.status === 200
      ? sessionQuery.data.data.active_stream
      : null;
  const hasActiveStream = !!activeStream;
  // Tells a turn the server started, as after an answered approval, from the
  // answer above it. Without it, resuming the turn takes that answer away.
  const activeStreamStartedAt = activeStream?.started_at ?? null;

  const hydrated = useMemo(() => {
    if (sessionQuery.data?.status !== 200 || !sessionId) return undefined;
    return convertChatSessionMessagesToUiMessages(
      sessionId,
      sessionQuery.data.data.messages ?? [],
      {
        isComplete: !hasActiveStream,
        activeTurnStartedAt: activeStreamStartedAt,
      },
    );
  }, [sessionQuery.data, sessionId, hasActiveStream, activeStreamStartedAt]);
  const hydratedMessages = hydrated?.messages as UiMessages | undefined;

  const {
    messages,
    setMessages,
    sendMessage,
    stop,
    status,
    error,
    isReconnecting,
    isFinishProbing,
    followBackendTurn,
  } = useCopilotStream({
    sessionId,
    sessionTenantScope: { organizationId: organizationID, teamId: null },
    hydratedMessages,
    activeTurnStartMessageId: hydrated?.activeTurnStartId ?? null,
    activeTurnStartedAt: activeStreamStartedAt,
    hasActiveStream,
    refetchSession: sessionQuery.refetch,
    copilotModel: undefined,
  });

  // A follow-up the queue refuses waits until this panel has finished
  // drawing the answer. One left behind when the panel closes or moves to
  // another chat, or the page unmounts, comes back with the next chat of the
  // same memory, which says why when it does. A closed panel shows no chat,
  // and opening it again starts a new one, so it sends into none.
  const { onSend, queuedMessages } = useBuilderChatSend({
    tenantScope: { organizationId: organizationID, teamId: null },
    sessionId: isOpen ? sessionId : null,
    status,
    isReconnecting,
    isFinishProbing,
    messages,
    setMessages,
    sendMessage,
    heldKey: session?.heldKey ?? null,
    setAsideReason: null,
  });

  // The seed fires from an effect so it runs only after the stream hook has
  // re-rendered bound to the just-created session.
  useEffect(() => {
    if (!sessionId || !pendingPromptRef.current) return;
    const prompt = pendingPromptRef.current;
    pendingPromptRef.current = null;
    sendMessage({ text: prompt });
  }, [sessionId, sendMessage]);

  // Switching scope invalidates the open conversation — reset everything and
  // bump the generation so an in-flight session create for the old scope is
  // discarded instead of binding its session under the new scope's name.
  const scopeIdentity = `${organizationID}:${scopeExpertID}`;
  const scopeRef = useRef(scopeIdentity);
  const scopeGenRef = useRef(0);
  useEffect(() => {
    return () => {
      scopeGenRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (scopeRef.current === scopeIdentity) return;
    scopeRef.current = scopeIdentity;
    scopeGenRef.current += 1;
    setIsOpen(false);
    setSession(null);
    setMessages([]);
    pendingPromptRef.current = null;
  }, [scopeIdentity, setMessages]);

  async function openWithSeed(seed: MemoryChatSeed) {
    // Latest requested seed wins: a second click during the create-session
    // window updates what gets auto-sent (and what retry re-sends).
    lastSeedRef.current = seed;
    setIsOpen(true);
    setStartError(false);
    if (openingGenRef.current === scopeGenRef.current) return;
    const generation = scopeGenRef.current;
    openingGenRef.current = generation;
    // Read before the session is created for whoever is signed in now.
    const heldKey = viewerID
      ? memoryChatHeldKey({
          viewerID,
          actingAsID: ImpersonationState.get(),
          scopeExpertID,
        })
      : null;
    setSession(null);
    setMessages([]);
    try {
      const response = (await createSession(
        scopeExpertID ? { data: { expert_id: scopeExpertID } } : { data: null },
      )) as unknown as { status: number; data?: { id?: string } };
      if (response.status !== 200 || !response.data?.id) {
        throw new Error("Failed to create memory chat session");
      }
      if (generation !== scopeGenRef.current) return;
      pendingPromptRef.current = MEMORY_CHAT_PROMPTS[lastSeedRef.current];
      setSession({ id: response.data.id, heldKey });
    } catch (err) {
      if (generation !== scopeGenRef.current) return;
      if (toastIfPlanRequired(err, "The memory chat needs an active plan")) {
        setIsOpen(false);
        return;
      }
      Sentry.captureException(err);
      setStartError(true);
    } finally {
      // Only release the lock if this call still owns it — a superseded
      // create must not unlock a newer scope's in-flight create.
      if (openingGenRef.current === generation) openingGenRef.current = null;
    }
  }

  function retryStart() {
    if (lastSeedRef.current) void openWithSeed(lastSeedRef.current);
  }

  function close() {
    setIsOpen(false);
  }

  return {
    isOpen,
    openWithSeed,
    close,
    retryStart,
    startError,
    isStarting: isOpen && !sessionId && !startError,
    sessionId,
    organizationId: organizationID,
    messages,
    status,
    error,
    stop,
    onSend,
    followBackendTurn,
    queuedMessages,
    isTurnSettling: isReconnecting || isFinishProbing || hasActiveStream,
  };
}
