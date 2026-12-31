"use client";

import { ChatInput } from "@/app/(platform)/copilot/components/ChatInput/ChatInput";
import { HomeRecap } from "@/app/(platform)/home/components/HomeRecap/HomeRecap";
import { tourTarget } from "@/lib/tour-targets";
import { useFirstRunTourAutoStart } from "@/app/(platform)/components/FirstRunTour/useFirstRunTourAutoStart";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { cn } from "@/lib/utils";
import { motion } from "framer-motion";
import { useEffect, type ComponentProps, type ReactNode } from "react";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useCopilotUIStore } from "../../store";
import {
  CLEAR_OF_BAND_CLASS,
  HOME_SCROLLER,
} from "../../helpers/floatingControlsBand";
import type { WorkspaceAttachment } from "../../helpers/workspaceAttachments";
import { ConnectionPicker } from "../ChatInput/components/ConnectionPicker/ConnectionPicker";
import { RecipientChip } from "../ChatInput/components/RecipientChip";
import { OnboardingIntroCard } from "../OnboardingIntroCard/OnboardingIntroCard";
import { useOnboardingIntroCard } from "../OnboardingIntroCard/useOnboardingIntroCard";
import { SuggestedTasksBlock } from "../SuggestedTasks/SuggestedTasksBlock";
import { useCollapsedSuggestions } from "../SuggestedTasks/useCollapsedSuggestions";
import { useSuggestedTasks } from "../SuggestedTasks/useSuggestedTasks";
import { ChatOwnerLine } from "./components/ChatOwnerLine";
import { EmptyHero } from "./components/EmptyHero";
import { PlanCard } from "./components/HomePlan/PlanCard";
import { PlanEndingStrip } from "./components/HomePlan/PlanEndingStrip";
import { ReadableChats } from "./components/HomePlan/ReadableChats";
import { getCardCopy } from "./components/HomePlan/helpers";
import { useEndingStrip } from "./components/HomePlan/useEndingStrip";
import { useHomePlan } from "./components/HomePlan/useHomePlan";
import { ExecutionTargetPicker } from "./components/ExecutionTargetPicker/ExecutionTargetPicker";
import { ExpertKickoffLoader } from "./components/ExpertKickoffLoader/ExpertKickoffLoader";
import { GreetingLoader } from "./components/GreetingLoader";
import { useHomeTeamChip } from "./components/TeamChip/useHomeTeamChip";
import {
  getComposerPlaceholder,
  getGreetingName,
  getIntroLine,
} from "./helpers";
import { useChatDestination } from "./useChatDestination";
import { useHomeComposer } from "./useHomeComposer";
import { useRecipientPicker } from "./useRecipientPicker";
import { useCanAddCompanyWide } from "@/components/contextual/TeamPicker/useCanAddCompanyWide";
import { TeamsNotLoaded } from "@/components/contextual/TeamPicker/TeamsNotLoaded";
import { useTeamsFailed } from "@/components/contextual/TeamPicker/useTeamsFailed";
import { useOrgTeamStore } from "@/services/org-team/store";
import { usePrivateResourceScope } from "@/services/org-team/private-resource-scope";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import { duration } from "@/components/styles/motion";

const COMPOSER_ID = "chat-input-empty";
const OWNER_LINE_ID = `${COMPOSER_ID}-owner`;

interface Props {
  isCreatingSession: boolean;
  onCreateSession: () => void | Promise<string>;
  onSend: (
    message: string,
    files?: File[],
    workspaceFiles?: WorkspaceAttachment[],
  ) => void | Promise<void>;
  /** Sends a suggested task, resolving to the chat it started. */
  onStartTask?: (message: string) => Promise<string | undefined>;
  isUploadingFiles?: boolean;
  droppedFiles?: File[];
  onDroppedFilesConsumed?: () => void;
  isInteractionLocked?: boolean;
  /** Out of usage, with nothing to wait for: the draft stays editable, and
   *  nothing sends. */
  isSendPaused?: boolean;
  /** Sending is paused because the chat's organization has no plan. */
  needsTeamPlan?: boolean;
  isKickoffStarting?: boolean;
  expertName?: string;
  createTeamId: string | null;
  onCreateTeamChange: (teamId: string | null) => void;
  isTeamContextReady: boolean;
  canSelectCreateTeam: boolean;
  /** Expert the new conversation will address; scopes workspace-file pickers. */
  expertId?: string | null;
  /** Starts voice mode from the + menu. Absent when the flag is off. */
  voiceMode?: ComponentProps<typeof ChatInput>["voiceMode"];
  /** The chat's approval-mode selector. Absent when the flag is off. */
  modeSelector?: ReactNode;
  /** Out of AutoPilot budget with a reset ahead: the composer sets the new
   *  chat's first message to send at the reset. */
  atReset?: ComponentProps<typeof ChatInput>["atReset"];
  /** Shown above the composer while sending is paused. */
  usageNotice?: ReactNode;
  /** The running-low hint, shown under the composer. */
  lowHint?: ReactNode;
}

export function EmptySession({
  isCreatingSession,
  onSend,
  onStartTask,
  isUploadingFiles,
  droppedFiles,
  onDroppedFilesConsumed,
  isInteractionLocked,
  isSendPaused: isUsagePaused = false,
  needsTeamPlan = false,
  isKickoffStarting,
  expertName,
  createTeamId,
  onCreateTeamChange,
  isTeamContextReady,
  canSelectCreateTeam,
  expertId = null,
  voiceMode,
  modeSelector,
  atReset: atUsageReset,
  usageNotice,
  lowHint,
}: Props) {
  const { user } = useAuth();
  const greetingName = getGreetingName(user);
  const isLocalPCEnabled = useGetFlag(Flag.LOCAL_PC_EXECUTOR);
  const resetNewChatExecutionTarget = useCopilotUIStore(
    (state) => state.resetNewChatExecutionTarget,
  );
  const newChatExecutionTarget = useCopilotUIStore(
    (state) => state.newChatExecutionTarget,
  );
  const intro = useOnboardingIntroCard();
  useFirstRunTourAutoStart({
    isPending: intro.isFirstRunPending,
    onFinished: intro.finishFirstRun,
  });

  const {
    options,
    experts,
    expertsById,
    isRosterLoaded,
    hasRosterFailed,
    recipient,
    selectedExpert,
    isLoadingRecipient,
    selectRecipient,
  } = useRecipientPicker();
  // An organization whose plan has ended is read-only: no new chats start.
  // Nor do they in one without a plan, on AutoGPT's own models.
  // The organization the new chat runs in decides: an expert's, where the
  // expert was hired (the roster lists only that organization's experts),
  // or the one a chat with Otto would be made in.
  const { organizationId } = useCopilotTenantScope();
  const rosterScope = usePrivateResourceScope();
  const plan = useHomePlan({
    organizationId: selectedExpert
      ? rosterScope.organizationId
      : organizationId,
    needsPlan: needsTeamPlan,
  });
  const endingStrip = useEndingStrip(plan.status);
  const planHint = plan.notice
    ? getCardCopy(plan.notice.kind, plan.notice.status).boxHint
    : null;
  // A message goes to a team, so it waits while the teams can't be loaded, and
  // the draft stays editable.
  const teamsFailed = useTeamsFailed() && !isTeamContextReady;
  const retryTeams = useOrgTeamStore((state) => state.retryTeams);
  const isSendPaused = isUsagePaused || teamsFailed;
  const atReset = teamsFailed ? undefined : atUsageReset;
  const isComposerDisabled =
    isCreatingSession ||
    !!isInteractionLocked ||
    (!isTeamContextReady && !teamsFailed) ||
    planHint !== null;
  const suggestions = useSuggestedTasks({
    surface: intro.isVisible ? "intro" : "home",
    onSend: onStartTask ?? onSend,
    enabled: !intro.isAwaitingGreeting,
    experts,
    expertsById,
    isRosterLoaded,
    hasRosterFailed,
    recipientID: recipient.id,
    selectRecipient,
    // A task starts its own chat only through onStartTask, which the page
    // withholds while it resolves the recipient or the turn is locked.
    canSend: Boolean(onStartTask) && !isComposerDisabled && !isSendPaused,
    isRecipientResolving: isLoadingRecipient,
  });
  const collapse = useCollapsedSuggestions();
  const introLine = isLoadingRecipient ? null : getIntroLine(selectedExpert);
  const recipientPicker = (
    <RecipientChip
      recipient={recipient}
      options={options}
      isLoading={isLoadingRecipient}
      isDisabled={isCreatingSession}
      onSelect={selectRecipient}
    />
  );

  const destination = useChatDestination({
    expertID: selectedExpert?.id ?? null,
    isLoadingRecipient,
    createTeamID: createTeamId,
    isTeamContextReady,
  });
  // An expert works in a team of its own, so there is none to pick, however
  // the expert was picked: in the greeting or through a link.
  const isForExpert = Boolean(selectedExpert) || isLoadingRecipient;
  const teamChip = useHomeTeamChip({
    destination,
    onSelect: onCreateTeamChange,
    composerID: COMPOSER_ID,
    canChange: canSelectCreateTeam && !isForExpert,
    isCreating: isCreatingSession,
    isLoading: !isTeamContextReady && !teamsFailed && !isForExpert,
    hasSentence: !intro.isVisible,
  });

  // An expert whose own place is the company's saves its workflows there, as
  // far as the person it works for may add any.
  const isInCompanyPlace = teamChip.place?.team === null;
  const companyPlace = useCanAddCompanyWide(
    isInCompanyPlace,
    destination.organizationID,
  );
  const knowsPlace = !companyPlace.isPending && !companyPlace.hasFailed;

  const { inputPlaceholder } = useHomeComposer({
    enabled:
      !intro.isVisible && !intro.isAwaitingGreeting && !isKickoffStarting,
    greetingPath: intro.isVisible ? intro.path : null,
  });

  useEffect(() => {
    resetNewChatExecutionTarget();
  }, [resetNewChatExecutionTarget]);

  if (isKickoffStarting) {
    return <ExpertKickoffLoader expertName={expertName} />;
  }

  return (
    <div
      data-slot={HOME_SCROLLER}
      className={cn(
        "relative flex h-full flex-1 items-start justify-center overflow-y-auto px-0 py-5 md:px-6 md:py-10",
        CLEAR_OF_BAND_CLASS,
      )}
    >
      {/* Which connection the new chat runs on, kept out of the composer and
          in the page corner, level with the inset header's controls. */}
      <div className="absolute top-3 right-3 z-floating empty:hidden">
        <ConnectionPicker className="ml-0" />
      </div>
      <motion.div
        className={cn("relative z-raised w-full text-center", "max-w-[1120px]")}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: duration.slow }}
      >
        <div
          className={cn(
            "mx-auto max-w-[52rem] pt-6",
            // Clear of a phone's floating controls. The regular hero has its
            // own room above it.
            intro.isVisible && "max-md:pt-14",
          )}
        >
          {intro.isVisible ? (
            <OnboardingIntroCard
              name={greetingName}
              greeting={intro.greeting}
              suggestions={suggestions}
              collapse={collapse}
              transcript={intro.transcript}
              disabled={isComposerDisabled || isSendPaused || !!atReset}
            />
          ) : intro.isAwaitingGreeting ? (
            // For as long as the pipeline is still writing, which can be
            // behind the first-run walkthrough. The orb it renders is the same
            // element the card above puts in its heading, so the swap
            // moves it there rather than replacing it.
            <GreetingLoader />
          ) : (
            <EmptyHero
              name={greetingName}
              intro={introLine}
              recipientPicker={recipientPicker}
              teamChip={teamChip.sentenceChip}
              teamChipRef={teamChip.sentenceChipRef}
              isInOrganization={teamChip.isInOrganization}
              isExpert={Boolean(selectedExpert)}
              expertRole={selectedExpert?.role}
            />
          )}

          {/* Held back while the greeting is on its way — it enters with
              the greeting page instead of sitting under a bare hero. */}
          {!intro.isAwaitingGreeting && (
            <div className={cn("mb-6", intro.isVisible && "max-w-[48rem]")}>
              <div
                {...tourTarget("composer")}
                className={cn(
                  "text-left transition-colors duration-300 ease-out",
                  // From md up the composer bleeds 1.25rem past the greeting's
                  // text; a phone has no margin to bleed into, so there it
                  // keeps to the text's edges. No chrome of its own: the
                  // composer card is the only outline on screen. The regular
                  // hero keeps it centered.
                  intro.isVisible
                    ? "max-w-[50.5rem] md:-mx-5"
                    : "mx-auto w-full max-w-[42rem]",
                )}
              >
                {plan.notice ? (
                  <PlanCard
                    key={`${plan.notice.status.org_id}-${plan.notice.kind}`}
                    {...plan.notice}
                    onCheckAgain={plan.checkAgain}
                  />
                ) : usageNotice && !plan.isUnsettled ? (
                  <div className="mb-3 text-left">{usageNotice}</div>
                ) : null}
                <ChatInput
                  inputId={COMPOSER_ID}
                  describedBy={
                    teamChip.isInOrganization && !plan.notice
                      ? OWNER_LINE_ID
                      : undefined
                  }
                  draftKey={`new:${selectedExpert?.id ?? expertId ?? "default"}`}
                  stacked
                  topStrip={endingStrip && <PlanEndingStrip {...endingStrip} />}
                  voiceMode={voiceMode}
                  modeSelector={modeSelector}
                  onSend={onSend}
                  disabled={isComposerDisabled}
                  sendDisabled={isSendPaused}
                  atReset={atReset}
                  isUploadingFiles={isUploadingFiles}
                  placeholder={getComposerPlaceholder({
                    readOnlyReason: planHint,
                    isAtReset: Boolean(atReset),
                    expertName: selectedExpert?.name ?? null,
                    isInOrganization:
                      teamChip.isInOrganization && !intro.isVisible,
                    team: teamChip.canChange
                      ? (teamChip.place?.team ?? null)
                      : null,
                    defaultPlaceholder: inputPlaceholder,
                  })}
                  className={cn(
                    "w-full max-md:[&_[data-slot=input-group-control]]:min-h-16",
                    "[&_textarea]:min-h-[4.5rem]",
                  )}
                  droppedFiles={droppedFiles}
                  onDroppedFilesConsumed={onDroppedFilesConsumed}
                  expertId={expertId}
                  expertName={expertName}
                  assistantName={selectedExpert?.name ?? expertName ?? null}
                  recipientPicker={
                    intro.isVisible ? (
                      <>
                        {recipientPicker}
                        {teamChip.composerChip}
                      </>
                    ) : (
                      teamChip.composerChip
                    )
                  }
                />
                {teamsFailed && !plan.notice && (
                  <TeamsNotLoaded onRetry={retryTeams} className="px-2 pt-3" />
                )}
                {teamChip.isInOrganization && !plan.notice && (
                  <ChatOwnerLine
                    id={OWNER_LINE_ID}
                    place={knowsPlace ? teamChip.place : null}
                    refusedExpert={
                      companyPlace.isRefused
                        ? (selectedExpert?.name ?? null)
                        : null
                    }
                  />
                )}
                {/* Where the chat runs, as a quiet row on the composer's own
                    edges. Not in the card's bottom row: that already holds
                    the +, the overflow menu, the mic and send, and has no
                    room for a computer and a folder at phone width. */}
                {!plan.notice &&
                (isLocalPCEnabled ||
                  newChatExecutionTarget.kind === "local") ? (
                  <ExecutionTargetPicker />
                ) : null}
                {lowHint}
              </div>
            </div>
          )}

          {plan.notice && (
            <ReadableChats
              organizationId={plan.notice.status.org_id}
              expertsById={expertsById}
            />
          )}

          {/* The greeting's list once the greeting has retired. Each task
              goes to its own owner, whoever the composer is addressed to. */}
          {!plan.notice &&
            !intro.isVisible &&
            !intro.isAwaitingGreeting &&
            suggestions.isStored && (
              <SuggestedTasksBlock
                suggestions={suggestions}
                collapse={collapse}
                disabled={isComposerDisabled || isSendPaused || !!atReset}
                className="mx-auto mb-6 max-w-[42rem]"
              />
            )}
        </div>

        {!intro.isVisible && !intro.isAwaitingGreeting && <HomeRecap />}
      </motion.div>
    </div>
  );
}
