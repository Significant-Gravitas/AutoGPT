import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import {
  getGetV2GetSessionQueryKey,
  getGetV2ListSessionsQueryKey,
  type postV2CreateSessionResponse,
  useGetV2ListChatTransports,
  useGetV2GetSession,
  useGetV2ListSessions,
  usePostV2CreateSession,
} from "@/app/api/__generated__/endpoints/chat/chat";
import type { CreateSessionRequest } from "@/app/api/__generated__/models/createSessionRequest";
import type { PublicChatSessionMetadata } from "@/app/api/__generated__/models/publicChatSessionMetadata";
import { useNewChatOrganization } from "./useNewChatOrganization";
import { SESSION_LIST_QUERY_KEY } from "./useSessionList";
import {
  type CopilotLlmAuthSelection,
  type NewChatExecutionTarget,
  useCopilotUIStore,
} from "./store";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import {
  takeExpertThreadSource,
  trackExpertThreadCreated,
} from "@/services/experts/expert-thread-source";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import * as Sentry from "@sentry/nextjs";
import { useQueryClient } from "@tanstack/react-query";
import { parseAsString, useQueryState, useQueryStates } from "nuqs";
import { v4 as uuidv4 } from "uuid";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  convertChatSessionMessagesToUiMessages,
  type TurnStatsMap,
} from "./helpers/convertChatSessionToUiMessages";
import {
  CREATE_SESSION_RETRY_DELAY_MS,
  resolveSessionDryRun,
  retryLostCreateResponse,
} from "./helpers";
import { isPaywallError } from "@/components/contextual/PaywallToast/helpers";
import { getSessionSentFrom } from "./sentFrom";
import {
  getAvailableLLMTransports,
  resolveCopilotLLMAuthSelection,
} from "./helpers/copilotLlmAuth";
import {
  getAutopilotModeChoice,
  useAutopilotModeStore,
} from "./autopilotModeStore";
import { useCopilotStreamStore } from "./copilotStreamStore";
import { latestExpertSessionParams } from "./expertSessionQuery";
import { decodeBuilderTenantScope } from "@/services/org-team/builder";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import {
  compareShadowWithSession,
  setStreamShadowRate,
} from "./stream/turnShadow";
import { ReportedSendError } from "./helpers/reportedSendError";
import {
  isOnboardingInterviewSession,
  isRememberedInterviewSession,
  rememberInterviewSession,
} from "./components/ChatMessagesContainer/InterviewSurfaceContext";
import { getRemovedChat } from "./helpers/removedChat";
import { organizationRefusal } from "./organizationRefusal";
import { refusedLocalStart } from "./refusedLocalStart";
import { backgroundRefreshInterval } from "./helpers/backgroundSubtasks";

interface UseChatSessionOptions {
  dryRun?: boolean;
  executionTarget?: NewChatExecutionTarget;
  expertId?: string | null;
  createRequestInit?: RequestInit;
  /** Off = keep the fresh new-task state addressed to the expert instead of
   *  jumping into their latest thread (``/copilot?expertId=…&new=1``). */
  adoptLatestExpertThread?: boolean;
}

type ExecutionTargetRequest = NonNullable<
  CreateSessionRequest["execution_target"]
>;

interface CreateSessionBodyArgs {
  copilotLlmAuth: CopilotLlmAuthSelection | null;
  resolvedLLMAuth: CopilotLlmAuthSelection;
  dryRun: boolean;
  expertId: string | null;
  executionTarget: ExecutionTargetRequest | null;
  options?: { expertKickoff?: boolean };
}

interface PendingCreate {
  id: string;
  request: string;
}

function createSessionData(
  pendingCreate: { current: PendingCreate | null },
  {
    copilotLlmAuth,
    resolvedLLMAuth,
    dryRun,
    expertId,
    executionTarget,
    options,
  }: CreateSessionBodyArgs,
) {
  const sessionData: CreateSessionRequest = {};
  // Only an explicit choice travels. Naming the route unconditionally
  // makes every new chat an override, which is how a connection picked
  // once quietly became the account's default and how a default changed
  // in Settings stopped taking effect: the server skips its own default
  // whenever the client names one. `copilotLlmAuth` is null until the
  // user actually picks, and null means "use whatever the server says".
  // A pick of Grok can't follow a chat to the user's computer, where the
  // picker locks it: the server chooses the connection instead.
  const cannotFollow =
    executionTarget?.kind === "local" && resolvedLLMAuth.authProvider === "xai";
  if (copilotLlmAuth !== null && !cannotFollow) {
    sessionData.llm_auth_provider = resolvedLLMAuth.authProvider;
    if (resolvedLLMAuth.authProvider !== "platform") {
      sessionData.llm_credential_id = resolvedLLMAuth.credentialId;
    }
  }
  if (executionTarget) sessionData.execution_target = executionTarget;
  if (dryRun) sessionData.dry_run = true;
  if (expertId) sessionData.expert_id = expertId;
  // Same rule as the route: only a mode the user picked travels, so a new
  // expert thread starts on the expert's own default rather than "auto".
  // It is part of the request, so a different pick names a new session.
  const pickedMode = getAutopilotModeChoice(null);
  if (pickedMode) sessionData.autopilot_mode = pickedMode;
  // Naming the session up front lets a retry after a lost response adopt
  // it. Kickoff is already get-or-create on the server.
  if (options?.expertKickoff) sessionData.expert_kickoff = true;
  else {
    const request = JSON.stringify(sessionData);
    if (pendingCreate.current?.request !== request) {
      // uuidv4({}) rather than crypto.randomUUID, which is missing on plain HTTP.
      pendingCreate.current = { id: uuidv4({}), request };
    }
    sessionData.session_id = pendingCreate.current.id;
  }
  return sessionData;
}

function createdSessionId(response: postV2CreateSessionResponse) {
  if (response.status !== 200 || !response.data?.id) {
    const error = new Error("Failed to create session");
    Sentry.captureException(error, {
      extra: { status: response.status },
    });
    throw error;
  }
  return response.data.id;
}

export function useChatSession({
  dryRun = false,
  executionTarget,
  expertId = null,
  createRequestInit,
  adoptLatestExpertThread = true,
}: UseChatSessionOptions = {}) {
  const [sessionId, setSessionId] = useQueryState("sessionId", parseAsString);
  const chatBegunHere = useCopilotUIStore((state) => state.chatBegunHere);
  const setChatBegunHere = useCopilotUIStore((state) => state.setChatBegunHere);
  const setChatThatIsNoRun = useCopilotUIStore(
    (state) => state.setChatThatIsNoRun,
  );
  const [{ organizationId, teamId }] = useQueryStates({
    organizationId: parseAsString,
    teamId: parseAsString,
  });
  const explicitScope = decodeBuilderTenantScope(organizationId, teamId);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const isOrgTeamLoaded = useOrgTeamStore(isWorkspaceOpen);
  const requestOrganizationId = explicitScope
    ? explicitScope.organizationId
    : activeOrgID;
  const requestTeamId = explicitScope ? explicitScope.teamId : activeTeamID;
  const isRequestScopeReady = explicitScope !== null || isOrgTeamLoaded;
  const queryClient = useQueryClient();
  const setExecutionTargetPickerOpen = useCopilotUIStore(
    (state) => state.setExecutionTargetPickerOpen,
  );
  const setExecutionTargetError = useCopilotUIStore(
    (state) => state.setExecutionTargetError,
  );
  const setNewChatExecutionTarget = useCopilotUIStore(
    (state) => state.setNewChatExecutionTarget,
  );
  const copilotLlmAuth = useCopilotUIStore((state) => state.copilotLlmAuth);
  const clearNewChatChoice = useAutopilotModeStore(
    (state) => state.clearNewChatChoice,
  );

  // A mode picked in a new chat belongs to that composer and recipient. Once
  // the user moves on without sending (another new chat, a different expert)
  // the pick must not travel with them, or it would override the next
  // expert's own default.
  useEffect(() => {
    if (!sessionId) clearNewChatChoice();
  }, [sessionId, expertId, clearNewChatChoice]);

  const transportsScope = useOrgConnectionScope(
    "transports",
    requestOrganizationId,
  );
  const transportQuery = useGetV2ListChatTransports({
    request: transportsScope.request,
    query: {
      queryKey: transportsScope.queryKey,
      enabled: transportsScope.ready && !sessionId,
      refetchOnWindowFocus: true,
      staleTime: 0,
    },
  });
  const chatTransports =
    transportQuery.data?.status === 200
      ? transportQuery.data.data.transports
      : undefined;

  const sessionQuery = useGetV2GetSession(sessionId ?? "", undefined, {
    query: {
      enabled: !!sessionId && isRequestScopeReady,
      queryKey: getTeamScopedQueryKey(
        getGetV2GetSessionQueryKey(sessionId ?? ""),
        requestOrganizationId,
        requestTeamId,
      ),
      refetchOnWindowFocus: false,
      refetchOnReconnect: true,
      refetchOnMount: true,
      refetchInterval: (query) => {
        const response = query.state.data;
        return response?.status === 200
          ? backgroundRefreshInterval(response.data)
          : false;
      },
      retry: (failureCount, error) =>
        !isDefinitiveSessionFailure(error) && failureCount < 3,
    },
    request: getTenantRequestInit(
      requestOrganizationId,
      requestTeamId,
      isRequestScopeReady,
    ),
  });

  // When dry-run mode is toggled, discard the current session so the next
  // send creates a fresh one with the correct dry_run flag.  Sessions are
  // immutable once created: dry_run cannot be changed after the fact.
  const prevDryRunRef = useRef(dryRun);
  useEffect(() => {
    if (prevDryRunRef.current !== dryRun) {
      prevDryRunRef.current = dryRun;
      if (sessionId) {
        setSessionId(null);
      }
    }
  }, [dryRun, sessionId, setSessionId]);

  // Invalidate query cache on session switch.
  // useChat destroys its Chat instance on id change, so messages are lost.
  // We invalidate BOTH the old session (stale after leaving) and the new
  // session (may have been cached before the user sent their last message,
  // so active_stream and messages could be outdated). This guarantees a
  // fresh fetch that gives the resume effect accurate hasActiveStream state.
  const prevSessionIdRef = useRef(sessionId);

  useEffect(() => {
    const prev = prevSessionIdRef.current;
    prevSessionIdRef.current = sessionId;
    if (prev && prev !== sessionId) {
      queryClient.invalidateQueries({
        queryKey: getGetV2GetSessionQueryKey(prev),
      });
    }
    if (sessionId) {
      queryClient.invalidateQueries({
        queryKey: getGetV2GetSessionQueryKey(sessionId),
      });
    }
  }, [sessionId, queryClient]);

  // Deep link /copilot?expertId=<id>: adopt the expert's latest thread. Only
  // the mount-time expertId adopts — a recipient picked in the UI after mount
  // must keep the fresh new-task state, not jump to the expert's old thread.
  // The once-per-expert latch lives in the UI store, NOT in a ref: the chat
  // host remounts on every sessionId change (CopilotPage keys the subtree),
  // and "New Chat" clears the expertId param asynchronously via nuqs — a
  // ref-based latch is wiped by the remount before the param clears, which
  // bounced New Chat straight back into the adopted thread.
  const [mountExpertId] = useState(expertId);
  const adoptedExpertThreads = useCopilotUIStore((s) => s.adoptedExpertThreads);
  const markExpertThreadAdopted = useCopilotUIStore(
    (s) => s.markExpertThreadAdopted,
  );
  // Once the user commits to a new thread by hitting send, adoption must stop:
  // `useSendMessage` flushes its pending first message on *any* sessionId
  // change, so a late adoption would post that message into the old thread.
  // The ref serves the adoption effect, the state this render's lock.
  const sendStartedRef = useRef(false);
  const [hasSendStarted, setHasSendStarted] = useState(false);
  // The id the last create named, kept while every attempt lost its response
  // so a resend of the same request adopts what that attempt may have saved.
  const pendingCreateRef = useRef<PendingCreate | null>(null);
  const canAdoptExpertSession =
    adoptLatestExpertThread &&
    !!expertId &&
    !sessionId &&
    expertId === mountExpertId &&
    !adoptedExpertThreads.has(expertId);

  const latestExpertSessionQuery = useGetV2ListSessions(
    latestExpertSessionParams(expertId),
    {
      query: {
        enabled: canAdoptExpertSession && isRequestScopeReady,
        queryKey: getTeamScopedQueryKey(
          getGetV2ListSessionsQueryKey(latestExpertSessionParams(expertId)),
          requestOrganizationId,
          requestTeamId,
        ),
        refetchOnWindowFocus: false,
      },
      request: getTenantRequestInit(
        requestOrganizationId,
        requestTeamId,
        isRequestScopeReady,
      ),
    },
  );

  useEffect(() => {
    if (!canAdoptExpertSession || !expertId) return;
    if (sendStartedRef.current) return;
    if (latestExpertSessionQuery.data?.status !== 200) return;
    const latest = latestExpertSessionQuery.data.data.sessions[0];
    if (!latest) return;
    markExpertThreadAdopted(expertId);
    setSessionId(latest.id);
  }, [
    canAdoptExpertSession,
    expertId,
    latestExpertSessionQuery.data,
    markExpertThreadAdopted,
    setSessionId,
  ]);

  // True while the deep-link adoption could still navigate away from the
  // new-task screen. Callers disable the composer for that window so a draft
  // (or a send) can't be swallowed by the navigation. Keyed on `isLoading`
  // rather than `isPending` so a failing request releases the composer instead
  // of locking it for the length of the retry schedule; `sendStartedRef` is
  // what actually guarantees a send is never misrouted.
  const isAdoptingExpertSession =
    canAdoptExpertSession &&
    !hasSendStarted &&
    latestExpertSessionQuery.isLoading;

  const freshSessionData =
    !!sessionId && sessionQuery.data?.status === 200 && !sessionQuery.isFetching
      ? sessionQuery.data.data
      : null;

  const streamShadowRate = useGetFlag(Flag.COPILOT_STREAM_SHADOW);
  useEffect(() => {
    setStreamShadowRate(streamShadowRate);
  }, [streamShadowRate]);

  useEffect(() => {
    if (sessionId && freshSessionData) {
      compareShadowWithSession(sessionId, freshSessionData);
    }
  }, [sessionId, freshSessionData]);

  // Expose active_stream info so the caller can trigger manual resume
  // after hydration completes (rather than relying on AI SDK's built-in
  // resume which fires before hydration).
  const hasActiveStream = !!freshSessionData?.active_stream;

  // Backend-reported start time of the active turn. Used to seed the
  // elapsed-time counter on mount so restored sessions show honest
  // "time since the backend started the turn" rather than "time since
  // this mount subscribed to the SSE".
  const activeStreamStartedAt =
    freshSessionData?.active_stream?.started_at ?? null;

  // Pagination metadata from the initial page load
  const hasMoreMessages = !!freshSessionData?.has_more_messages;

  const oldestSequence = freshSessionData?.oldest_sequence ?? null;

  // Memoize so the effect in useCopilotPage doesn't infinite-loop on a new
  // array reference every render. Re-derives only when query data changes.
  // When the session is complete (no active stream), mark dangling tool
  // calls as completed so stale spinners don't persist after refresh.
  // Kept as a memo with the compiler on: effects depend on this array, and
  // useHydrateOnStreamEnd compares it by reference to tell a fresh refetch
  // from the snapshot it saw when the stream ended.
  const { hydratedMessages, historicalTurnStats, activeTurnStartMessageId } =
    useMemo(() => {
      if (!freshSessionData || !sessionId)
        return {
          hydratedMessages: undefined,
          historicalTurnStats: new Map() as TurnStatsMap,
          activeTurnStartMessageId: null,
        };
      const result = convertChatSessionMessagesToUiMessages(
        sessionId,
        freshSessionData.messages ?? [],
        {
          isComplete: !hasActiveStream,
          activeTurnStartedAt: activeStreamStartedAt,
        },
      );
      return {
        hydratedMessages: result.messages,
        historicalTurnStats: result.stats,
        activeTurnStartMessageId: result.activeTurnStartId,
      };
    }, [freshSessionData, sessionId, hasActiveStream, activeStreamStartedAt]);

  const { mutateAsync: createSessionMutation, isPending: isCreatingSession } =
    usePostV2CreateSession({
      mutation: {
        retry: retryLostCreateResponse,
        retryDelay: CREATE_SESSION_RETRY_DELAY_MS,
      },
      request: explicitScope
        ? getTenantRequestInit(
            explicitScope.organizationId,
            explicitScope.teamId,
          )
        : createRequestInit,
    });

  async function createSession(options?: { expertKickoff?: boolean }) {
    if (sessionId) return sessionId;
    if (!isRequestScopeReady)
      throw new ReportedSendError("Organization is still loading");
    // Latched for the life of this mount, including on failure: once the user
    // has asked for a new thread, auto-navigating them into an old one is
    // never the right recovery.
    sendStartedRef.current = true;
    setHasSendStarted(true);
    const transports =
      chatTransports ??
      (transportQuery.isError ? undefined : await loadChatTransports());
    const resolvedLLMAuth = resolveCopilotLLMAuthSelection(
      transports,
      copilotLlmAuth,
    );
    const availableTransports = getAvailableLLMTransports(transports);
    if (transports === undefined) {
      toast({
        variant: "destructive",
        title: "Could not check AI connections",
        description: "Refresh the page and try again.",
      });
      throw new ReportedSendError("Could not load AI connections");
    }
    if (availableTransports.length === 0) {
      // NoAIConnectionNotice above the composer says how to fix this and
      // stays put; the toast only marks that this send went nowhere.
      toast({
        variant: "destructive",
        title: "No AI connection is set up",
        description:
          "Your message is back in the composer. See the notice above it for how to connect a model.",
      });
      throw new ReportedSendError("No AI connection is set up");
    }
    if (!resolvedLLMAuth) {
      toast({
        variant: "destructive",
        title: "Choose an AI connection",
        description:
          "Select the connection your expert should use before starting a new task.",
      });
      throw new ReportedSendError("AI connection selection required");
    }
    if (
      copilotLlmAuth !== null &&
      copilotLlmAuth.authProvider !== "platform" &&
      resolvedLLMAuth.authProvider === "platform"
    ) {
      toast({
        title: "AI connections changed",
        description:
          "The next task will use the available connection when it starts.",
      });
    }

    const target = sessionExecutionTargetRequest(executionTarget);
    if (executionTarget?.kind === "local" && !target) {
      const message =
        "Choose a connected computer and folder before starting a Local PC chat.";
      setExecutionTargetError(message);
      setExecutionTargetPickerOpen(true);
      toast({
        variant: "destructive",
        title: "Choose a Local PC folder",
        description: message,
      });
      throw new ReportedSendError(message);
    }

    try {
      const response = await createSessionMutation({
        data: createSessionData(pendingCreateRef, {
          copilotLlmAuth,
          resolvedLLMAuth,
          dryRun,
          expertId,
          executionTarget: target,
          options,
        }),
      });
      const newSessionId = createdSessionId(response);
      pendingCreateRef.current = null;
      useCopilotStreamStore
        .getState()
        .bindPendingFirstSendToSession(newSessionId);
      useAutopilotModeStore.getState().bindNewChatToSession(newSessionId);
      setChatBegunHere(newSessionId);
      setSessionId(newSessionId);
      // Taken on every new chat, so a source never outlives its send.
      const source = takeExpertThreadSource();
      if (expertId) trackExpertThreadCreated(expertId, source);
      queryClient.invalidateQueries({
        queryKey: SESSION_LIST_QUERY_KEY,
      });
      return newSessionId;
    } catch (error) {
      if (!(error instanceof TypeError)) pendingCreateRef.current = null;
      if (isLocalTargetConflict(error) && executionTarget?.kind === "local") {
        const { title, message, target } = await refusedLocalStart(
          error,
          executionTarget,
          createRequestInit,
        );
        // Unless they chose something else meanwhile.
        const { newChatExecutionTarget } = useCopilotUIStore.getState();
        if (newChatExecutionTarget === executionTarget) {
          setNewChatExecutionTarget(target);
          setExecutionTargetError(message);
          if (!target.directoryRef) setExecutionTargetPickerOpen(true);
        }
        toast({ variant: "destructive", title, description: message });
        throw new ReportedSendError(message);
      }
      if (
        error instanceof ApiError &&
        error.response?.detail === "xai_local_pc_unsupported"
      ) {
        const message =
          "Grok can't run on your computer. Pick another connection, or start a Cloud chat.";
        toast({
          variant: "destructive",
          title: "Grok can't run this chat",
          description: message,
        });
        throw new ReportedSendError(message);
      }
      const refusal = organizationRefusal(error);
      if (refusal) {
        // What couldn't be checked says nothing against the choice, so it
        // stands for the next try. One that is off is dropped, unless they
        // chose something else meanwhile.
        const { newChatExecutionTarget } = useCopilotUIStore.getState();
        if (refusal.isOff && newChatExecutionTarget === executionTarget) {
          setNewChatExecutionTarget({ kind: "cloud" });
          setExecutionTargetError(refusal.message);
        }
        toast({
          variant: "destructive",
          title: refusal.isOff
            ? "This chat can't run on your computer"
            : "Couldn't check your organization's settings",
          description: refusal.isOff
            ? `${refusal.message} Send your message again to run it in the cloud.`
            : refusal.message,
        });
        throw new ReportedSendError(refusal.message);
      }
      // The caller owns the one toast for this failure (see
      // toastSendFailure); toasting here as well stacked two contradictory
      // messages. A paywall is an account state, not a fault.
      if (
        !isPaywallError(error) &&
        !(
          error instanceof Error && error.message === "Failed to create session"
        )
      ) {
        Sentry.captureException(error);
      }
      throw error;
    }
  }

  // A send typed before the connection list arrives waits for it instead of
  // being refused; `cancelRefetch: false` joins the request already in flight.
  async function loadChatTransports() {
    const { data } = await transportQuery.refetch({ cancelRefetch: false });
    return data?.status === 200 ? data.data.transports : undefined;
  }

  // Raw messages from the initial page — exposed for cross-page
  // tool output matching by useLoadMoreMessages.
  const rawSessionMessages =
    freshSessionData?.messages != null
      ? ((freshSessionData.messages ?? []) as unknown[])
      : [];

  // The actual dry_run value stored in the session's metadata, read directly
  // from the API response. This reflects what the session was ACTUALLY created
  // with — not the user's current UI preference (isDryRun store).
  //
  // Design intent: the global isDryRun store is only used when creating NEW
  // sessions. Once a session exists, its dry_run flag is immutable and should
  // be read from here rather than from the store, which may have changed.
  const sessionDryRun = freshSessionData
    ? resolveSessionDryRun(sessionQuery.data)
    : false;

  const sessionExecutionTarget =
    sessionId && sessionQuery.data?.status === 200
      ? readSessionExecutionTarget(sessionQuery.data.data.metadata)
      : null;

  const sessionChatStatus = (
    freshSessionData as { chat_status?: string } | undefined
  )?.chat_status;

  const storedLlmAuthProvider =
    sessionQuery.data?.status === 200
      ? sessionQuery.data.data.metadata?.llm_auth_provider
      : null;
  const sessionLlmAuthProvider:
    | "platform"
    | "codex"
    | "microsoft_365_copilot"
    | "xai"
    | null = sessionId
    ? storedLlmAuthProvider === "codex" ||
      storedLlmAuthProvider === "microsoft_365_copilot" ||
      storedLlmAuthProvider === "xai"
      ? storedLlmAuthProvider
      : "platform"
    : null;
  const sessionLlmCredentialId =
    sessionId && sessionQuery.data?.status === 200
      ? (sessionQuery.data.data.metadata?.llm_credential_id ?? null)
      : null;
  // What the AutoPilot budget follows: the session's own connection, or for a
  // new chat the one it will start on (null until that is known).
  const chatLlmAuthProvider = sessionId
    ? sessionLlmAuthProvider
    : (resolveCopilotLLMAuthSelection(
        executionTarget?.kind === "local"
          ? chatTransports?.filter((t) => t.auth_provider !== "xai")
          : chatTransports,
        copilotLlmAuth,
      )?.authProvider ?? null);

  // The expert this session actually belongs to, straight off the session
  // response rather than the URL — the ?expertId= param only describes what
  // the NEXT session will be and is absent on most ways of reaching a thread.
  // Read from the query rather than `freshSessionData` (which nulls out during
  // background refetches) so the expert header doesn't blink.
  const sessionExpertId =
    sessionQuery.data?.status === 200
      ? (sessionQuery.data.data.expert_id ?? null)
      : null;
  const sessionOrganizationId =
    sessionQuery.data?.status === 200
      ? (sessionQuery.data.data.organization_id ?? null)
      : null;
  const newChatOrganization = useNewChatOrganization({
    expertID: sessionId ? null : expertId,
    organizationID: requestOrganizationId,
  });
  // The one organization the chat runs in, whose plan and usage count: what a
  // send, the picker and the plan notices go by. The server opens a chat only
  // in the organization the request names, so until the chat loads, or if it
  // can't or names none, that is the one.
  const chatOrganizationId = sessionId
    ? (sessionOrganizationId ?? requestOrganizationId)
    : newChatOrganization.organizationID;
  // A link that names no organization asks for the chat in the open
  // workspace, which may not be the chat's. A new chat's isn't known while
  // its expert loads, nor, with Otto, while the workspace is still opening.
  const isUsageOrganizationPending = sessionId
    ? explicitScope === null && sessionQuery.data?.status !== 200
    : newChatOrganization.isLoading ||
      (!newChatOrganization.isSettled && !isRequestScopeReady);
  const sessionTeamId =
    sessionQuery.data?.status === 200
      ? (sessionQuery.data.data.team_id ?? null)
      : null;
  const sessionTenantScope =
    sessionQuery.data?.status === 200
      ? {
          organizationId: sessionQuery.data.data.organization_id ?? null,
          teamId: sessionQuery.data.data.team_id ?? null,
        }
      : undefined;

  const sessionAutopilotMode =
    sessionQuery.data?.status === 200
      ? (sessionQuery.data.data.metadata?.autopilot_mode ?? null)
      : null;

  const isInterviewRead =
    sessionQuery.data?.status === 200 &&
    isOnboardingInterviewSession(sessionQuery.data.data.metadata);
  const interviewReadId =
    isInterviewRead && sessionQuery.data?.status === 200
      ? sessionQuery.data.data.id
      : null;
  // A read that says the session is an interview is remembered, so the tab
  // still knows after the read itself is dropped from the cache.
  useEffect(() => {
    if (interviewReadId) rememberInterviewSession(interviewReadId);
  }, [interviewReadId]);
  const isInterviewSession =
    isRememberedInterviewSession(sessionId) || isInterviewRead;

  const sessionSentFrom =
    sessionQuery.data?.status === 200
      ? getSessionSentFrom(sessionQuery.data.data.metadata)
      : null;

  // A run of a team expert's routine: nobody writes in it.
  const isRoutineRun =
    sessionQuery.data?.status === 200 &&
    !!sessionQuery.data.data.metadata?.team_routine_run;
  // One whose session isn't read yet can be one too, but for a chat begun here.
  const isUnread = !!sessionId && sessionQuery.data?.status !== 200;
  const mayBeRoutineRun =
    isRoutineRun || (isUnread && sessionId !== chatBegunHere);
  useEffect(() => {
    setChatThatIsNoRun(mayBeRoutineRun ? null : sessionId);
  }, [sessionId, mayBeRoutineRun, setChatThatIsNoRun]);

  // Several people talk in a multiplayer chat.
  const sessionIsMultiplayer =
    sessionQuery.data?.status === 200
      ? !!sessionQuery.data.data.is_multiplayer
      : false;

  return {
    sessionId,
    setSessionId,
    /** The session GET as last fetched; null while a fetch is in flight. */
    sessionView: freshSessionData,
    sessionLlmAuthProvider,
    sessionLlmCredentialId,
    chatLlmAuthProvider,
    sessionExpertId,
    chatOrganizationId,
    isUsageOrganizationPending,
    sessionTeamId,
    sessionTenantScope,
    isAdoptingExpertSession,
    hydratedMessages,
    rawSessionMessages,
    historicalTurnStats,
    activeTurnStartMessageId,
    hasActiveStream,
    activeStreamStartedAt,
    hasMoreMessages,
    oldestSequence,
    // Only treat the session as loading during the INITIAL fetch (no cached
    // data yet). Background refetches keep the input enabled — otherwise a
    // fill+Enter race can trigger handleSend while ``disabled`` briefly
    // flips back to ``true`` mid-refetch, silently dropping the message.
    // A chat opened without its organization in the link waits for the
    // workspace first, which the query reports as not loading.
    isLoadingSession:
      sessionQuery.isLoading || (!!sessionId && !isRequestScopeReady),
    isChatTransportPending: !sessionId && transportQuery.isPending,
    isSessionError: sessionQuery.isError,
    // Another account's session and a missing one are the same 404 by design.
    isSessionNotFound: isDefinitiveSessionFailure(sessionQuery.error),
    removedChat: getRemovedChat(sessionQuery.error),
    createSession,
    isCreatingSession,
    refetchSession: sessionQuery.refetch,
    sessionDryRun,
    sessionExecutionTarget,
    sessionChatStatus,
    sessionSentFrom,
    sessionAutopilotMode,
    sessionIsMultiplayer,
    isInterviewSession,
    isRoutineRun,
    mayBeRoutineRun,
  };
}

function sessionExecutionTargetRequest(
  target: NewChatExecutionTarget | undefined,
): ExecutionTargetRequest | null {
  if (!target) return null;
  if (target.kind === "cloud") return { kind: "cloud" };
  if (target.machineID && target.connectionID && target.projectID) {
    return {
      kind: "local",
      machine_id: target.machineID,
      expected_connection_id: target.connectionID,
      project_id: target.projectID,
    };
  }
  if (
    !target.machineID ||
    !target.connectionID ||
    !target.browseID ||
    !target.directoryRef
  ) {
    return null;
  }
  return {
    kind: "local",
    machine_id: target.machineID,
    expected_connection_id: target.connectionID,
    browse_id: target.browseID,
    directory_ref: target.directoryRef,
    // Left out when there are none, so a one-folder chat asks as before.
    ...(target.extraFolders?.length
      ? {
          extra_directories: target.extraFolders.map((folder) => ({
            browse_id: folder.browseID,
            directory_ref: folder.directoryRef,
          })),
        }
      : {}),
  };
}

function readSessionExecutionTarget(metadata?: PublicChatSessionMetadata) {
  const target = metadata?.execution_target;
  if (!target || target.kind === "cloud") return { kind: "cloud" as const };
  if (!("machine_id" in target)) return null;
  return {
    kind: "local" as const,
    machine_id: target.machine_id,
    allowed_root: target.allowed_root,
    // The first folder first. A chat from before folders were added has no
    // list, and reads as a list of one.
    folders: target.folders?.length
      ? target.folders
      : [{ folder_id: "f0", allowed_root: target.allowed_root }],
    // The saved project the chat started from, with what it could not find.
    project: target.project ?? null,
  };
}

// A client-named id another session already holds: the next send names a
// fresh one, so the chosen computer and folder still stand.
const SESSION_ID_IN_USE = "Session id already in use";

function isLocalTargetConflict(error: unknown): error is ApiError {
  return (
    error instanceof ApiError &&
    error.status === 409 &&
    error.message !== SESSION_ID_IN_USE
  );
}

function isDefinitiveSessionFailure(error: unknown) {
  return (
    error instanceof ApiError &&
    (error.status === 403 || error.status === 404 || error.status === 410)
  );
}
