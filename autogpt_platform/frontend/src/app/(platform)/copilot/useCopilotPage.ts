import { useSearchParams } from "next/navigation";
import { decodeBuilderTenantScope } from "@/services/org-team/builder";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useCompleteBrainDumpGreeting } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useStableCallback } from "@/hooks/useStableCallback";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { isValidUUID } from "@/lib/utils";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { trackBrainDump } from "@/services/onboarding/brain-dump-analytics";
import {
  peekGreetingDone,
  setGreetingDone,
  takeIntroAwaitingFollowup,
} from "@/services/onboarding/brain-dump-handoff";
import type { UIMessage } from "ai";
import { parseAsString, useQueryState } from "nuqs";
import {
  useEffect,
  useInsertionEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useCopilotStreamStore } from "./copilotStreamStore";
import {
  buildKickoffMessage,
  getKickoffAttemptToken,
  isKickoffMessage,
  shouldClearKickoffParam,
  type ExpertKickoffMetadata,
} from "./expertKickoff";
import {
  concatWithAssistantMerge,
  type TurnStatsMap,
} from "./helpers/convertChatSessionToUiMessages";
import {
  forgetHeldFollowUp,
  rememberHeldFollowUp,
  takeHeldFollowUps,
} from "./helpers/heldFollowUps";
import { queueFollowUpMessage } from "./helpers/queueFollowUpMessage";
import { startReplyTiming } from "./helpers/replyTiming";
import { stripReplayPrefix } from "./helpers/stripReplayPrefix";
import type { WorkspaceAttachment } from "./helpers/workspaceAttachments";
import { useChatConnections } from "./components/ChatInput/components/ConnectionPicker/useChatConnections";
import { useCopilotUIStore } from "./store";
import { useChatDraftAccess } from "./components/ChatInput/useChatDraft";
import { restoreFailedDraft } from "./components/ChatInput/useChatInput";
import { sessionDraftKey } from "./components/SendAtReset/helpers";
import { useChatSession } from "./useChatSession";
import { useCopilotNotifications } from "./useCopilotNotifications";
import { useCopilotPendingChips } from "./useCopilotPendingChips";
import { useCopilotRuntimeStream } from "./useCopilotRuntimeStream";
import { useCopilotStream } from "./useCopilotStream";
import { useExpertKickoff } from "./useExpertKickoff";
import { resolveExpertIdentity, useExpertMap } from "./useExpertMap";
import { useDispatchTracking } from "./useDispatchTracking";
import { useLoadMoreMessages } from "./useLoadMoreMessages";
import { useReplyTiming } from "./useReplyTiming";
import { recoverFailedDeferredSend, useSendMessage } from "./useSendMessage";
import { useSessionTitlePoll } from "./useSessionTitlePoll";
import { useSettleGate } from "./useSettleGate";
import { useWorkflowImportAutoSubmit } from "./useWorkflowImportAutoSubmit";
import { useCanAddCompanyWide } from "@/components/contextual/TeamPicker/useCanAddCompanyWide";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { useOrgTeamStore } from "@/services/org-team/store";
import { canPickCreateTeam } from "./helpers/createTeamPicker";

function trimVisibleMessagesForActiveRestore(messages: UIMessage[]) {
  const lastUserIndex = messages.findLastIndex(
    (message) => message.role === "user",
  );
  if (lastUserIndex === -1 || lastUserIndex === messages.length - 1) {
    return messages;
  }
  return messages.slice(0, lastUserIndex + 1);
}

function hasAssistantTail(messages: UIMessage[]) {
  const lastUserIndex = messages.findLastIndex(
    (message) => message.role === "user",
  );
  return lastUserIndex !== -1 && lastUserIndex < messages.length - 1;
}

function mergeTurnStats(
  pagedTurnStats: TurnStatsMap,
  currentTurnStats: TurnStatsMap | undefined,
) {
  const merged = new Map(pagedTurnStats);
  currentTurnStats?.forEach((v, k) => merged.set(k, v));
  return merged;
}

function readCachedSessionMessages(sessionId: string | null) {
  return sessionId
    ? useCopilotStreamStore.getState().getMessageSnapshot(sessionId)
    : [];
}

function getLatestKickoffAttemptToken(messages: UIMessage[]) {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const attemptToken = getKickoffAttemptToken(messages[index]);
    if (attemptToken) return attemptToken;
  }
  return null;
}

function useCopilotPageSession() {
  const { user, isUserLoading, isLoggedIn } = useAuth();
  const isLocalPCEnabled = useGetFlag(Flag.LOCAL_PC_EXECUTOR);
  const newChatExecutionTarget = useCopilotUIStore(
    (s) => s.newChatExecutionTarget,
  );
  const [expertIdParam] = useQueryState("expertId", parseAsString);
  const [newThreadParam] = useQueryState("new", parseAsString);
  // An empty one names no expert, and the request would leave it out.
  const expertId = expertIdParam || null;
  const [kickoffParam, setKickoffParam] = useQueryState(
    "kickoff",
    parseAsString,
  );
  const isDryRun = useCopilotUIStore((s) => s.isDryRun);
  const setInitialPrompt = useCopilotUIStore((s) => s.setInitialPrompt);
  const setArtifactTenantScope = useCopilotUIStore(
    (state) => state.setArtifactTenantScope,
  );
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const { mutate: completeGreeting } = useCompleteBrainDumpGreeting();
  const searchParams = useSearchParams();
  const linkScope = decodeBuilderTenantScope(
    searchParams.get("organizationId"),
    searchParams.get("teamId"),
  );
  // A link to a company and no team starts a chat in the company's own place,
  // for whoever may add workflows there. For anybody else the link names no
  // place, and the picked team or General takes the chat.
  const companyPlace = useCanAddCompanyWide(
    linkScope !== null &&
      linkScope.teamId === null &&
      !searchParams.get("sessionId") &&
      !expertId,
    linkScope?.organizationId ?? null,
  );
  const explicitCreateScope = companyPlace.isRefused ? null : linkScope;
  const {
    teamId: selectedCreateTeamId,
    setTeamId: setCreateTeamId,
    hasTeams: hasCreateTeams,
    isReady: isSelectedTeamContextReady,
    teamsFailed: createTeamsFailed,
  } = useCreateTeamSelection(
    companyPlace.isRefused ? linkScope?.organizationId : undefined,
  );
  const createOrganizationId = linkScope
    ? linkScope.organizationId
    : activeOrgID;
  // From a new chat's send until its create succeeds or fails, the chat's
  // team is the one it was sent to, whatever is picked meanwhile.
  const [startingChat, setStartingChat] = useState<{
    teamId: string | null;
  } | null>(null);
  const createTeamId = startingChat
    ? startingChat.teamId
    : explicitCreateScope
      ? explicitCreateScope.teamId
      : selectedCreateTeamId;
  // The server puts an expert's chat in the expert's own team, so that one
  // starts without the teams too.
  const isTeamContextReady =
    (explicitCreateScope !== null && !companyPlace.isPending) ||
    (explicitCreateScope === null && isSelectedTeamContextReady) ||
    (createTeamsFailed && expertId !== null);
  const teamRequestInit = getTenantRequestInit(
    createOrganizationId,
    createTeamId,
    isTeamContextReady,
  );

  const {
    sessionId,
    setSessionId,
    sessionView,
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
    isLoadingSession,
    isChatTransportPending,
    isSessionError,
    isSessionNotFound,
    removedChat,
    createSession,
    isCreatingSession,
    refetchSession,
    sessionDryRun,
    sessionExecutionTarget,
    sessionChatStatus,
    sessionSentFrom,
    sessionAutopilotMode,
    sessionIsMultiplayer,
    isInterviewSession,
    isRoutineRun,
    mayBeRoutineRun,
  } = useChatSession({
    dryRun: isDryRun,
    executionTarget: isLocalPCEnabled ? newChatExecutionTarget : undefined,
    expertId,
    adoptLatestExpertThread: !newThreadParam,
    createRequestInit: teamRequestInit,
    isLinkPlaceRefused: companyPlace.isRefused,
  });

  async function startChat(...args: Parameters<typeof createSession>) {
    setStartingChat({ teamId: createTeamId });
    return await createSession(...args).finally(() => setStartingChat(null));
  }

  // Where the page reads and creates: the loaded chat's own organization as
  // the server gave it, null for an old chat with none. It differs from the
  // organization the chat runs in only for such a chat, and for a new chat with
  // an expert hired in another one.
  const pageOrganizationId = sessionTenantScope
    ? sessionTenantScope.organizationId
    : createOrganizationId;
  const {
    tier: chatTier,
    isTierKnown,
    refetch: refetchConnections,
  } = useChatConnections(
    chatOrganizationId,
    sessionLlmAuthProvider,
    sessionLlmCredentialId,
  );
  const wasQueuedRef = useRef(false);
  useEffect(() => {
    // Not known while the chat is fetched again, which says nothing about the
    // queue.
    if (sessionChatStatus === undefined) return;
    const isQueued = sessionChatStatus === "queued";
    // A turn that leaves the queue may have been sent back because the plan
    // changed, so ask again what the picker may offer.
    if (wasQueuedRef.current && !isQueued) void refetchConnections();
    wasQueuedRef.current = isQueued;
  }, [sessionChatStatus, refetchConnections]);

  const {
    expertsById,
    isLoadingExperts,
    hasExpertsSettled,
    hasExpertsErrored,
  } = useExpertMap({
    organizationId: pageOrganizationId,
    teamId: sessionId ? sessionTeamId : createTeamId,
    isReady: sessionId ? sessionTenantScope !== undefined : isTeamContextReady,
  });
  const validExpertIdParam =
    expertIdParam && isValidUUID(expertIdParam) ? expertIdParam : null;
  // Day one only fires for an expert we can still address. `onKickoff` writes
  // its opening turn through `sendNewMessage`, bypassing the `onSend` archive
  // guard, so a bogus id, an unreadable roster or a fired expert has to fall
  // through to the read-only thread rather than reach the kickoff path.
  const kickoffExpert = validExpertIdParam
    ? expertsById.get(validExpertIdParam)
    : undefined;
  const kickoffExpertId =
    hasExpertsSettled && kickoffExpert?.isArchived === false
      ? kickoffExpert.id
      : null;
  const isKickoffResolving =
    kickoffParam === "1" && validExpertIdParam !== null && isLoadingExperts;

  useEffect(() => {
    if (kickoffParam !== "1") return;
    if (!shouldClearKickoffParam(hasExpertsSettled, kickoffExpertId)) return;
    void setKickoffParam(null, { history: "replace" });
  }, [hasExpertsSettled, kickoffExpertId, kickoffParam, setKickoffParam]);

  // An open session owns its identity: the URL param only describes who the
  // NEXT session will address, and it is absent whenever a thread is reached
  // from global search, a bookmark or a shared link.
  const activeExpertId = sessionId ? sessionExpertId : expertId;
  const expertIdentity = resolveExpertIdentity(activeExpertId, expertsById, {
    settled: hasExpertsSettled,
    errored: hasExpertsErrored,
  });
  const isResolvingExpertIdentity = Boolean(
    activeExpertId && !hasExpertsSettled,
  );
  const isExpertSendLocked =
    isResolvingExpertIdentity || Boolean(expertIdentity?.isArchived);

  useEffect(() => {
    setArtifactTenantScope(
      sessionId
        ? (sessionTenantScope ?? null)
        : { organizationId: createOrganizationId, teamId: createTeamId },
    );
  }, [
    createOrganizationId,
    createTeamId,
    sessionId,
    sessionTenantScope,
    setArtifactTenantScope,
  ]);

  const streamArgs = {
    userId: user?.id ?? null,
    sessionId,
    sessionTenantScope,
    sessionView,
    hydratedMessages,
    rawSessionMessages,
    sessionAuthProvider: sessionLlmAuthProvider,
    sessionCredentialId: sessionLlmCredentialId,
    activeTurnStartMessageId,
    activeTurnStartedAt: activeStreamStartedAt,
    hasActiveStream,
    refetchSession,
    // Sent whenever the picker can set it. The tier control is not behind
    // CHAT_MODE_OPTION -- it renders from the server's connection offer --
    // so gating the value on that flag silently ran the turn on the tier the
    // user had not chosen. Entitlement is the server's call, not the flag's.
    copilotModel: chatTier,
  };
  return {
    user,
    isUserLoading,
    isLoggedIn,
    kickoffParam,
    setKickoffParam,
    kickoffExpertId,
    isKickoffResolving,
    setInitialPrompt,
    completeGreeting,
    sessionId,
    setSessionId,
    sessionExpertId,
    activeExpertId,
    isAdoptingExpertSession,
    hydratedMessages,
    rawSessionMessages,
    historicalTurnStats,
    activeStreamStartedAt,
    hasMoreMessages,
    oldestSequence,
    isLoadingSession,
    isSessionError,
    isSessionNotFound,
    removedChat,
    createSession: startChat,
    isCreatingSession: isCreatingSession || startingChat !== null,
    sessionDryRun,
    sessionExecutionTarget,
    sessionChatStatus,
    sessionSentFrom,
    sessionAutopilotMode,
    sessionIsMultiplayer,
    isInterviewSession,
    isRoutineRun,
    mayBeRoutineRun,
    chatLlmAuthProvider,
    expertIdentity,
    isResolvingExpertIdentity,
    isExpertSendLocked,
    streamArgs,
    expertId,
    chatOrganizationId,
    pageOrganizationId,
    isUsageOrganizationPending,
    isTierKnown,
    sessionLlmCredentialId,
    sessionTeamId,
    sessionTenantScope,
    createTeamId,
    setCreateTeamId,
    hasCreateTeams,
    createLinkScope: explicitCreateScope,
    isTeamContextReady,
    createTeamsFailed,
    isChatTransportPending,
  };
}

type CopilotPageSession = ReturnType<typeof useCopilotPageSession>;
type CopilotPageStream =
  | ReturnType<typeof useCopilotStream>
  | ReturnType<typeof useCopilotRuntimeStream>;

function useCopilotPageChat(
  session: CopilotPageSession,
  stream: CopilotPageStream,
) {
  const {
    user,
    isUserLoading,
    isLoggedIn,
    kickoffParam,
    setKickoffParam,
    kickoffExpertId,
    isKickoffResolving,
    setInitialPrompt,
    completeGreeting,
    sessionId,
    setSessionId,
    sessionExpertId,
    isAdoptingExpertSession,
    hydratedMessages,
    rawSessionMessages,
    historicalTurnStats,
    activeStreamStartedAt,
    hasMoreMessages,
    oldestSequence,
    isLoadingSession,
    isSessionError,
    isSessionNotFound,
    removedChat,
    createSession,
    isCreatingSession,
    sessionDryRun,
    sessionExecutionTarget,
    sessionChatStatus,
    sessionSentFrom,
    sessionAutopilotMode,
    sessionIsMultiplayer,
    isInterviewSession,
    isRoutineRun,
    mayBeRoutineRun,
    chatLlmAuthProvider,
    expertIdentity,
    isResolvingExpertIdentity,
    isExpertSendLocked,
    expertId,
    chatOrganizationId,
    pageOrganizationId,
    isUsageOrganizationPending,
    isTierKnown,
    sessionLlmCredentialId,
    sessionTeamId,
    sessionTenantScope,
    createTeamId,
    setCreateTeamId,
    hasCreateTeams,
    createLinkScope,
    isTeamContextReady,
    createTeamsFailed,
    isChatTransportPending,
  } = session;
  const runtimeStream = "appendLocalUserRows" in stream ? stream : null;
  const {
    followBackendTurn,
    messages: currentMessages,
    sendMessage,
    stop,
    status,
    error,
    isReconnecting,
    isFinishProbing,
    isRestoringActiveSession,
    isUserStoppingRef,
    isUserStopping,
    rateLimitMessage,
    platformLimitFailure,
    dismissRateLimit,
    providerLimit,
    dismissProviderLimit,
  } = stream;
  const kickoffAttemptToken = getLatestKickoffAttemptToken(currentMessages);

  const { pagedMessages, pagedTurnStats, hasMore, isLoadingMore, loadMore } =
    useLoadMoreMessages({
      sessionId,
      sessionTenantScope,
      initialOldestSequence: runtimeStream
        ? runtimeStream.oldestSequence
        : oldestSequence,
      initialHasMore: hasMoreMessages,
      initialPageRawMessages: rawSessionMessages,
    });

  // Merge the older-pages and current-page stat maps; current-page (historical)
  // wins on overlap since it was persisted more recently.
  const currentTurnStats = runtimeStream
    ? runtimeStream.turnStats
    : historicalTurnStats;
  const turnStats = mergeTurnStats(pagedTurnStats, currentTurnStats);

  // Ref that mirrors whether a stream turn is currently in-flight.
  // Updated on every commit, before any effect or handler runs, so it always
  // reflects the latest status — unlike reading `status` inside onSend (which
  // captures the closure's render-cycle value and can be stale for a frame).
  // Setting it to true *before* calling sendMessage prevents rapid
  // double-presses from both routing to /stream before React can re-render
  // with status="submitted".
  const isTurnActive =
    !isUserStopping && (status === "streaming" || status === "submitted");
  const { isDispatching, trackDispatch } = useDispatchTracking(isTurnActive);
  const isInflight = isTurnActive || isDispatching;
  const isInflightRef = useRef(isInflight);
  useInsertionEffect(() => {
    isInflightRef.current = isInflight;
  });

  // Whether this tab has finished drawing the previous turn. The server's
  // turn can end well before the screen does: the smoothing transform paces
  // text out word by word (copilotStreamSmoothing.ts), and the post-finish
  // probe may still turn into a reconnect. A follow-up the backend refused
  // to queue (409, no active turn) waits here before going out as a new
  // turn — see onSend.
  const isLocalStreamSettled =
    !isInflight && !isFinishProbing && !isReconnecting;
  // A held follow-up learns whether the stream settled (send now) or the
  // hook went away first (the chat host unmounts on a chat switch and on
  // reload; the follow-up then stays in sessionStorage, see below).
  const { waitUntilSettled: waitForLocalSettle, markUnsettled } =
    useSettleGate(isLocalStreamSettled);

  // Follow-ups waiting on the settle above. Shown as "Queued" chips beside
  // the backend-buffered ones, since from the user's side they are the same
  // thing. Mirrored into sessionStorage: this host is unmounted on a chat
  // switch and gone on a reload, and the only copy was in memory.
  const [heldFollowUps, setHeldFollowUps] = useState<string[]>([]);
  function holdFollowUp(forSessionId: string, text: string) {
    setHeldFollowUps((prev) => [...prev, text]);
    rememberHeldFollowUp(forSessionId, text);
  }
  function releaseFollowUp(forSessionId: string, text: string) {
    setHeldFollowUps((prev) => {
      const index = prev.indexOf(text);
      return index === -1 ? prev : prev.filter((_, i) => i !== index);
    });
    forgetHeldFollowUp(forSessionId, text);
  }
  useEffect(() => {
    if (!sessionId) return;
    const leftBehind = takeHeldFollowUps(sessionId);
    if (leftBehind.length === 0) return;
    setInitialPrompt(leftBehind.join("\n\n"));
    toast({
      title: "Follow-up not sent",
      description:
        "You left the chat before it could go out. It's back in the composer.",
    });
  }, [sessionId, setInitialPrompt]);

  // Combine paginated messages with current page messages, merging consecutive
  // assistant UIMessages at the page boundary so reasoning + response parts
  // stay in a single bubble. Paged messages are older history prepended before
  // the current page.
  // Memoised on their inputs so the stripReplayPrefix memos below only re-run
  // when the messages actually change, not on every render once older pages
  // are loaded. The memos in this chain stay with the compiler on: effects
  // here and in the chat (queued chips, voice mode, the stream snapshot)
  // depend on the identity of the lists they produce.
  const rawMessages = useMemo(
    () => concatWithAssistantMerge(pagedMessages, currentMessages),
    [pagedMessages, currentMessages],
  );
  // Kept as a memo: this reads the stream store outside React, which rewrites
  // the snapshot as messages arrive; the restore view keeps the copy it read
  // when the chat opened.
  const cachedSessionMessages = useMemo(
    () => readCachedSessionMessages(sessionId),
    [sessionId],
  );
  const cachedRawMessages = useMemo(
    () => concatWithAssistantMerge(pagedMessages, cachedSessionMessages),
    [pagedMessages, cachedSessionMessages],
  );

  // Drop / trim assistant messages whose leading text is a replay of an
  // earlier assistant (Claude Agent SDK's `--resume` behaviour). See
  // helpers/stripReplayPrefix.ts for the three cases.
  const messages = useMemo(() => stripReplayPrefix(rawMessages), [rawMessages]);
  const cachedMessages = useMemo(
    () => stripReplayPrefix(cachedRawMessages),
    [cachedRawMessages],
  );
  // The runtime's restore state is a passive notice; it never trims the list.
  const restoreStatusMessage = runtimeStream?.restoreStatusMessage ?? null;
  const displayMessages = useMemo(() => {
    if (!isRestoringActiveSession || runtimeStream) return messages;
    if (hasAssistantTail(cachedMessages)) return cachedMessages;
    return trimVisibleMessagesForActiveRestore(messages);
  }, [isRestoringActiveSession, runtimeStream, messages, cachedMessages]);

  // Chip state machine (peek sync + auto-continue promotion + mid-turn poll)
  // lives in a dedicated hook so this component is just glue.
  const { queuedMessages, queueMessage, holdForStop } = useCopilotPendingChips({
    sessionTenantScope,
    sessionId,
    status,
    messages,
    ...("setMessages" in stream
      ? { setMessages: stream.setMessages }
      : {
          appendLocalUserRows: stream.appendLocalUserRows,
          drainedCount: stream.drainedCount,
        }),
  });

  // Every follow-up queued before a Stop was either read by the stopped turn
  // or discarded. The discarded ones go to this chat's own draft, which is
  // still right if the user switched chats while the cancel ran. When the
  // server can't tell which it discarded, the chips stay as they are.
  const stoppedChatDraft = useChatDraftAccess(
    sessionId ? sessionDraftKey(sessionId) : undefined,
  );
  async function stopAndGiveBackQueued() {
    const queued = queuedMessages;
    const settleQueue = holdForStop();
    const discarded = await stop().catch((error: unknown) => {
      settleQueue([]);
      throw error;
    });
    settleQueue(discarded ? queuedOrDiscarded(queued, discarded) : []);
    if (!discarded?.length) return;
    const text = discarded.join("\n\n");
    stoppedChatDraft.write((current) => restoreFailedDraft(current, text));
    const one = discarded.length === 1;
    toast({
      title: one ? "Queued message not sent" : "Queued messages not sent",
      description: `Stop cancels what Otto hadn't read yet. ${one ? "It's" : "They're"} back in the composer of the chat you stopped.`,
    });
  }

  useCopilotNotifications(sessionId);

  const { sendMessage: sendTimedMessage } = useReplyTiming({
    sessionId,
    messages: displayMessages,
    status,
    isSettled: isLocalStreamSettled,
    isQueued: sessionChatStatus === "queued",
    isUserStopping,
    streamClient: runtimeStream ? "stream-runtime" : "ai-sdk",
    sendMessage,
  });

  function markTurnStarted() {
    isInflightRef.current = true;
    markUnsettled();
  }

  const {
    onSend: sendNewMessage,
    waitUntilTierKnown,
    isUploadingFiles,
    pendingSend,
    setPendingFileParts,
  } = useSendMessage({
    sessionId,
    isSessionScopeReady: sessionTenantScope !== undefined,
    isTierKnown,
    sessionOrganizationId: pageOrganizationId,
    sessionTeamId: sessionId ? sessionTeamId : createTeamId,
    chatOrganizationId,
    sendMessage: sendTimedMessage,
    createSession,
    isUserStoppingRef,
    trackDispatch(send) {
      markTurnStarted();
      return trackDispatch(send);
    },
  });

  // Wrap sendNewMessage with queue-in-flight routing: if a session is active
  // and a turn is already running, POST the follow-up text to the pending
  // endpoint so the backend buffers it; otherwise fall through to normal send.
  async function sendOrQueue(
    message: string,
    files?: File[],
    workspaceFiles?: WorkspaceAttachment[],
    metadata?: ExpertKickoffMetadata,
  ) {
    const trimmed = message.trim();
    const hasAttachments =
      (files?.length ?? 0) > 0 || (workspaceFiles?.length ?? 0) > 0;
    if (!trimmed && !hasAttachments) return;
    if (isExpertSendLocked) return;

    const timing = startReplyTiming({
      isNewChat: !sessionId,
      isExpert: Boolean(session.activeExpertId),
    });

    // Sending anything retires the greeting for good: flag it done on
    // the server (kept in the DB, just never shown again) and cache the
    // fact locally so no future visit even has to ask.
    if (!peekGreetingDone(user?.id)) {
      completeGreeting(undefined, {
        onSuccess: () => setGreetingDone(user?.id),
        // Retiring the greeting is bookkeeping — the worst case is
        // seeing it once more — so a failure must never surface here.
        onError: () => undefined,
      });
    }
    if (takeIntroAwaitingFollowup()) {
      trackBrainDump("intro_followup_sent", { chars: trimmed.length });
    }

    let heldForLocalSettle = false;
    // A loop, not an `if`: a held follow-up re-checks the in-flight ref once
    // the screen settles, because another held follow-up may have dispatched
    // a new turn in the same settle (in which case this one queues behind
    // it) — and never sends while a turn is still being drawn.
    while (sessionId && isInflightRef.current) {
      if (hasAttachments) {
        toast({
          title: "Please wait to attach files",
          description:
            "File attachments can't be queued until the current response finishes.",
          variant: "destructive",
        });
        return;
      }

      try {
        await queueFollowUpMessage(sessionId, trimmed, sessionTenantScope);
        if (heldForLocalSettle) releaseFollowUp(sessionId, trimmed);
        queueMessage(trimmed);
        return;
      } catch (err) {
        // Any other failure propagates to the composer, which restores the
        // draft and shows the one toast for it.
        if (
          !(err instanceof Error && err.name === "QueueFollowUpNotActiveError")
        ) {
          if (heldForLocalSettle) releaseFollowUp(sessionId, trimmed);
          throw err;
        }
      }

      // The backend's turn is already over, but this tab may still be
      // drawing it. Starting a second `useChat` request now cuts the live
      // answer off mid-sentence: AI SDK only streams into the last message
      // while its id matches, and the new user bubble takes that slot (see
      // midTurnSplit.ts). Hold the follow-up until the local stream has
      // settled, then send it as a normal turn below the finished answer.
      if (!heldForLocalSettle) holdFollowUp(sessionId, trimmed);
      heldForLocalSettle = true;
      if (!(await waitForLocalSettle())) return;
    }

    // Mark in-flight synchronously before dispatching so a rapid second
    // press sees isInflightRef.current=true and routes to the queue path
    // instead of triggering a duplicate /stream POST.
    if (sessionId) markTurnStarted();
    if (heldForLocalSettle && sessionId) {
      releaseFollowUp(sessionId, trimmed);
      // Resolve once dispatched, not when the whole answer has streamed:
      // the composer's enqueue path is waiting on this, and holding it for
      // the entire turn would lock Enter and the queue button again.
      void sendNewMessage(
        message,
        files,
        workspaceFiles,
        metadata,
        timing,
      ).catch((err: unknown) =>
        recoverFailedDeferredSend(trimmed, [], err, chatOrganizationId),
      );
      return;
    }
    return await sendNewMessage(
      message,
      files,
      workspaceFiles,
      metadata,
      timing,
    );
  }
  const sendOrQueueLatest = useStableCallback(sendOrQueue);

  // A send waits for the chat's model tier before it is routed: by then an
  // earlier one that waited too has gone out, and this one queues behind it.
  async function sendInOrder(...args: Parameters<typeof sendOrQueue>) {
    if (!sessionId || isTierKnown) return await sendOrQueue(...args);
    if (!(await waitUntilTierKnown()))
      throw new Error("The chat was closed before the message was sent");
    const [, files, workspaceFiles] = args;
    // Files can't queue; throwing gives them back to the composer.
    if (isInflightRef.current && (files?.length || workspaceFiles?.length))
      throw new Error(
        "Files can't be sent until the current response finishes",
      );
    return await sendOrQueueLatest(...args);
  }
  // One function for the host's lifetime that runs the latest `sendInOrder`,
  // so the chat actions and the composer keep their props across flushes.
  const onSend = useStableCallback(
    async (...args: Parameters<typeof sendOrQueue>) => {
      await sendInOrder(...args);
    },
  );
  // A suggested task records which chat its message started.
  const onStartTask = useStableCallback((message: string) =>
    sendInOrder(message),
  );

  // Only the runtime's sends go unconfirmed; one sent again starts a turn.
  function resendUnconfirmed() {
    if (!runtimeStream?.resendUnconfirmed()) {
      toast({
        title: "Message not sent again",
        description:
          "Another message is still sending, or this one arrived after all.",
      });
      return;
    }
    markTurnStarted();
  }

  useWorkflowImportAutoSubmit({
    onSend: sendInOrder,
    setPendingFileParts,
    isSendLocked:
      isExpertSendLocked || isChatTransportPending || !isTeamContextReady,
    isPrefillLocked:
      isExpertSendLocked || (!isTeamContextReady && !createTeamsFailed),
  });

  const { isKickoffStarting } = useExpertKickoff({
    organizationId: pageOrganizationId,
    userId: user?.id ?? null,
    expertId: kickoffExpertId,
    kickoff: kickoffParam === "1",
    sessionId,
    sessionExpertId,
    hasPersistedExpertHistory:
      sessionId && hydratedMessages !== undefined
        ? hydratedMessages.some((message) => !isKickoffMessage(message))
        : null,
    kickoffAttemptToken,
    isClientThreadEmpty: messages.every(isKickoffMessage),
    onAdoptSession: setSessionId,
    async onKickoff(id, attemptToken) {
      const kickoffMessage = buildKickoffMessage(id, attemptToken);
      // Untimed: nobody pressed send, the page opened an expert's first day.
      await sendNewMessage(
        kickoffMessage.text,
        undefined,
        undefined,
        kickoffMessage.metadata,
      );
    },
    onSettled() {
      void setKickoffParam(null, { history: "replace" });
    },
  });

  useSessionTitlePoll({ sessionId, status, isReconnecting });

  return {
    sessionId,
    sessionOrganizationId: pageOrganizationId,
    chatOrganizationId,
    isUsageOrganizationPending,
    sessionTeamId: sessionId ? sessionTeamId : createTeamId,
    messages: displayMessages,
    status,
    error,
    stop: stopAndGiveBackQueued,
    isReconnecting,
    isFinishProbing,
    isRestoringActiveSession,
    restoreStatusMessage,
    activeStreamStartedAt,
    isUserStopping,
    isLoadingSession,
    isSessionLoaded: sessionTenantScope !== undefined,
    isSessionError,
    isSessionNotFound,
    removedChat,
    isCreatingSession,
    isUploadingFiles,
    pendingSend,
    isUserLoading,
    isLoggedIn,
    createSession,
    onSend,
    onStartTask,
    onResendUnconfirmed: runtimeStream ? resendUnconfirmed : undefined,
    // onEnqueue delegates to onSend, which internally routes to the queue
    // endpoint when isInflightRef.current is true.
    onEnqueue: onSend,
    queuedMessages:
      heldFollowUps.length > 0
        ? [...queuedMessages, ...heldFollowUps]
        : queuedMessages,
    hasMoreMessages: hasMore,
    isLoadingMore,
    loadMore,
    turnStats,
    rateLimitMessage,
    platformLimitFailure,
    dismissRateLimit,
    providerLimit,
    dismissProviderLimit,
    // sessionDryRun is the CURRENT session's immutable dry_run flag from API,
    // used to render the banner. The global `isDryRun` preference (for new
    // sessions) lives in the store and is consumed by the toggle button.
    sessionDryRun,
    sessionExecutionTarget,
    sessionChatStatus,
    sessionSentFrom,
    sessionAutopilotMode,
    sessionIsMultiplayer,
    isInterviewSession,
    isRoutineRun,
    mayBeRoutineRun,
    chatLlmAuthProvider,
    sessionLlmCredentialId,
    expertIdentity,
    isResolvingExpertIdentity,
    isAdoptingExpertSession,
    isKickoffStarting: isKickoffResolving || isKickoffStarting,
    createTeamId,
    setCreateTeamId,
    isTeamContextReady,
    canSelectCreateTeam:
      hasCreateTeams && canPickCreateTeam(expertId, createLinkScope),
    followBackendTurn,
  };
}

// One entry point per stream hook: the compiler cannot memoise a hook picked
// at runtime. The host mounts one or the other, keyed by the stream flag.
export function useCopilotPage() {
  const session = useCopilotPageSession();
  const stream = useCopilotStream(session.streamArgs);
  return useCopilotPageChat(session, stream);
}

export function useCopilotRuntimePage() {
  const session = useCopilotPageSession();
  const stream = useCopilotRuntimeStream(session.streamArgs);
  return useCopilotPageChat(session, stream);
}

// A follow-up still being sent at the click has no chip in `queued` yet, but
// the server may have taken it in before the Stop and discarded it.
function queuedOrDiscarded(
  queued: readonly string[],
  discarded: readonly string[],
) {
  const late = [...discarded];
  for (const text of queued) {
    const index = late.indexOf(text);
    if (index !== -1) late.splice(index, 1);
  }
  return [...queued, ...late];
}
