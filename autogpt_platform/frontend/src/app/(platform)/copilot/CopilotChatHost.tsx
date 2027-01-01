"use client";
import { ChatContainer } from "./components/ChatContainer/ChatContainer";
import { InterviewSurfaceContext } from "./components/ChatMessagesContainer/InterviewSurfaceContext";
import type { FloatingControls } from "./components/ChatMessagesContainer/components/ThreadHeader";
import { LocalPCBadge } from "./components/LocalPCBadge/LocalPCBadge";
import { LocalPCComputerUseConsent } from "./components/LocalPCComputerUseConsent/LocalPCComputerUseConsent";
import { ProviderLimitDialog } from "./components/ProviderLimitDialog/ProviderLimitDialog";
import { RateLimitGate } from "./components/RateLimitResetDialog/RateLimitGate";
import { RecordWorkflow } from "./components/RecordWorkflow/RecordWorkflow";
import { canTakeMessages } from "./components/ChatContainer/helpers";
import { stopsEveryChat } from "./useChatPlan";
import { useCopilotPage, useCopilotRuntimePage } from "./useCopilotPage";
import { OrgPlanBanner } from "../components/OrgPlanBanner/OrgPlanBanner";
import { ConversationOrganization } from "./components/ConversationOrganization/ConversationOrganization";
import { ChatUsageOrganizationContext } from "./ChatUsageOrganizationContext";
import { useShareShownChat } from "./shownChatStore";
import { CopilotTenantScopeProvider } from "./CopilotTenantScopeContext";
import { FlaskConicalIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useUsageExperience } from "@/services/usageExperience/useUsageExperience";
import { RoutineRunMedia } from "@/providers/known-pictures/known-pictures";
import { useRateLimitRefresh } from "./components/RateLimitResetDialog/useRateLimitRefresh";

interface Props {
  droppedFiles: File[];
  onDroppedFilesConsumed: () => void;
  /** Which layout floats its controls over the chat's top-left corner on
   *  small viewports. */
  floatingControls?: FloatingControls;
}

type CopilotPage = ReturnType<typeof useCopilotPage>;

/**
 * Session-scoped chat host. Parent mounts this with `key={sessionId}` so
 * session-local view state resets on switch, while the stream itself is
 * preserved in a per-session runtime registry. Keyed again by the stream
 * flag, so flags resolving after mount swap the stream hook by remounting.
 */
export function CopilotChatHost(props: Props) {
  const isStreamRuntime = useGetFlag(Flag.COPILOT_STREAM_RUNTIME) === true;
  return isStreamRuntime ? (
    <RuntimeChatHostBody key="stream-runtime" {...props} />
  ) : (
    <AiSdkChatHostBody key="ai-sdk" {...props} />
  );
}

function AiSdkChatHostBody(props: Props) {
  const page = useCopilotPage();
  const usage = useUsageExperience(page.chatOrganizationId);
  const usageRefresh = useRateLimitRefresh(page.rateLimitMessage, usage.retry);
  return (
    <ChatHostView
      {...props}
      page={page}
      usage={usage}
      usageRefresh={usageRefresh}
    />
  );
}

function RuntimeChatHostBody(props: Props) {
  const page = useCopilotRuntimePage();
  const usage = useUsageExperience(page.chatOrganizationId);
  const usageRefresh = useRateLimitRefresh(page.rateLimitMessage, usage.retry);
  return (
    <ChatHostView
      {...props}
      page={page}
      usage={usage}
      usageRefresh={usageRefresh}
    />
  );
}

function ChatHostView({
  droppedFiles,
  onDroppedFilesConsumed,
  floatingControls,
  page,
  usage,
  usageRefresh,
}: Props & {
  page: CopilotPage;
  usage: ReturnType<typeof useUsageExperience>;
  usageRefresh: ReturnType<typeof useRateLimitRefresh>;
}) {
  const isRecordingEnabled = useGetFlag(Flag.WORKFLOW_RECORDING);
  const {
    sessionId,
    sessionOrganizationId,
    chatOrganizationId,
    isUsageOrganizationPending,
    sessionTeamId,
    messages,
    status,
    error,
    stop,
    isReconnecting,
    isFinishProbing,
    isRestoringActiveSession,
    restoreStatusMessage,
    activeStreamStartedAt,
    isUserStopping,
    createSession,
    onSend,
    onStartTask,
    onResendUnconfirmed,
    onEnqueue,
    queuedMessages,
    isLoadingSession,
    isSessionLoaded,
    isSessionError,
    isSessionNotFound,
    removedChat,
    isCreatingSession,
    isUploadingFiles,
    pendingSend,
    hasMoreMessages,
    isLoadingMore,
    loadMore,
    turnStats,
    rateLimitMessage,
    platformLimitFailure,
    dismissRateLimit,
    providerLimit,
    dismissProviderLimit,
    sessionDryRun,
    sessionExecutionTarget,
    sessionChatStatus,
    sessionSentFrom,
    sessionAutopilotMode,
    isInterviewSession,
    isRoutineRun,
    mayBeRoutineRun,
    chatLlmAuthProvider,
    sessionLlmCredentialId,
    expertIdentity,
    isResolvingExpertIdentity,
    isAdoptingExpertSession,
    isKickoffStarting,
    createTeamId,
    setCreateTeamId,
    isTeamContextReady,
    canSelectCreateTeam,
    followBackendTurn,
  } = page;
  useShareShownChat({
    sessionId,
    organizationId: isSessionLoaded ? sessionOrganizationId : undefined,
    isUnavailable: isSessionNotFound || (isSessionError && !isSessionLoaded),
  });
  const isLocalSession =
    !!sessionId && sessionExecutionTarget?.kind === "local";
  function dismissAfterProviderChange() {
    usageRefresh.release();
    dismissRateLimit();
  }

  // Home tells of the plan of the organization the new chat runs in, which is
  // another one than the page's for an expert hired there.
  const isHomeAboutThisOrganization =
    isUsageOrganizationPending || chatOrganizationId === sessionOrganizationId;
  // An open chat's message box says why it is off, where there is one.
  const hasMessageBox =
    !!sessionId &&
    !isSessionNotFound &&
    canTakeMessages({ isRoutineRun, expertIdentity });
  const { stoppedPlan, isLoading: isPlanLoading } = useOrgWork(
    hasMessageBox ? sessionOrganizationId : null,
  );
  const isToldInBox =
    hasMessageBox && (isPlanLoading || stopsEveryChat(stoppedPlan));

  return (
    <ChatUsageOrganizationContext value={chatOrganizationId}>
      <CopilotTenantScopeProvider
        organizationId={sessionOrganizationId}
        teamId={sessionTeamId}
      >
        {/* The chat's own organization's plan, as its composer reads it. Under
          the page's other notices, or in their place, clearing the floating
          controls, while there are none. */}
        <OrgPlanBanner
          organizationId={sessionOrganizationId}
          isToldOnPage={sessionId ? isToldInBox : isHomeAboutThisOrganization}
          className="mx-4 mt-3 peer-empty:mt-4 max-lg:peer-empty:mt-16"
        />
        <ConversationOrganization organizationId={sessionOrganizationId} />
        {isLocalSession ? (
          <>
            <div className="flex flex-wrap items-center gap-2 px-4 pt-1.5">
              <LocalPCBadge
                sessionID={sessionId}
                machineID={sessionExecutionTarget.machine_id}
                allowedRoot={sessionExecutionTarget.allowed_root}
                folders={sessionExecutionTarget.folders}
              />
              {isRecordingEnabled ? (
                <RecordWorkflow key={sessionId} sessionID={sessionId} />
              ) : null}
            </div>
            <LocalPCComputerUseConsent
              key={`local-pc-consent-${sessionId}`}
              sessionID={sessionId}
            />
          </>
        ) : null}
        {/* Only shown when the CURRENT session is confirmed dry_run via its
          immutable metadata. Never based on the global isDryRun preference
          (which only predicts future sessions). */}
        {sessionId && sessionDryRun && (
          <div className="flex items-center justify-center gap-1.5 bg-warning-surface px-3 py-1.5 text-caption font-medium text-warning-foreground">
            <Icon icon={FlaskConicalIcon} size={13} />
            Test mode — this session runs workflows as simulation
          </div>
        )}
        <div className="min-h-0 flex-1 overflow-hidden">
          <InterviewSurfaceContext value={isInterviewSession}>
            <RoutineRunMedia isRun={mayBeRoutineRun}>
              <ChatContainer
                isRoutineRun={isRoutineRun}
                isUsageRefused={!!rateLimitMessage || usageRefresh.guarded}
                usageFailure={platformLimitFailure}
                onDismissUsage={dismissAfterProviderChange}
                usageRefresh={usageRefresh}
                usage={usage}
                isUsageOrganizationPending={isUsageOrganizationPending}
                chatAuthProvider={chatLlmAuthProvider}
                chatCredentialId={sessionLlmCredentialId}
                messages={messages}
                status={status}
                error={error}
                sessionId={sessionId}
                sessionOrganizationId={sessionOrganizationId}
                sessionTeamId={sessionTeamId}
                sessionChatStatus={sessionChatStatus}
                sessionSentFrom={sessionSentFrom}
                sessionAutopilotMode={sessionAutopilotMode}
                isLoadingSession={isLoadingSession}
                isSessionError={isSessionError}
                isSessionLoaded={isSessionLoaded}
                isSessionNotFound={isSessionNotFound}
                removedChat={removedChat}
                isCreatingSession={isCreatingSession}
                isReconnecting={isReconnecting}
                isFinishProbing={isFinishProbing}
                isRestoringActiveSession={isRestoringActiveSession}
                restoreStatusMessage={restoreStatusMessage}
                activeStreamStartedAt={activeStreamStartedAt}
                isUserStopping={isUserStopping}
                onCreateSession={createSession}
                onSend={onSend}
                onStartTask={onStartTask}
                onResendUnconfirmed={onResendUnconfirmed}
                onStop={stop}
                onEnqueue={onEnqueue}
                queuedMessages={queuedMessages}
                isUploadingFiles={isUploadingFiles}
                pendingSend={pendingSend}
                hasMoreMessages={hasMoreMessages}
                isLoadingMore={isLoadingMore}
                onLoadMore={loadMore}
                droppedFiles={droppedFiles}
                onDroppedFilesConsumed={onDroppedFilesConsumed}
                turnStats={turnStats}
                expertIdentity={expertIdentity}
                isResolvingExpertIdentity={isResolvingExpertIdentity}
                isAdoptingExpertSession={isAdoptingExpertSession}
                isKickoffStarting={isKickoffStarting}
                createTeamId={createTeamId}
                onCreateTeamChange={setCreateTeamId}
                isTeamContextReady={isTeamContextReady}
                canSelectCreateTeam={canSelectCreateTeam}
                onBackendTurn={followBackendTurn}
                floatingControls={floatingControls}
                isLocalSession={isLocalSession}
              />
            </RoutineRunMedia>
          </InterviewSurfaceContext>
        </div>
        <RateLimitGate
          refreshState={usageRefresh}
          rateLimitMessage={rateLimitMessage}
          failure={platformLimitFailure}
          sessionId={sessionId}
          onDismiss={dismissRateLimit}
          onSendNow={onSend}
        />
        <ProviderLimitDialog
          failure={providerLimit}
          sessionId={sessionId}
          onDismiss={dismissProviderLimit}
        />
      </CopilotTenantScopeProvider>
    </ChatUsageOrganizationContext>
  );
}
