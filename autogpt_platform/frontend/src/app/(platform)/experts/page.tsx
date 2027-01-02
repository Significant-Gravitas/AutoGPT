"use client";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { Expert } from "@/app/api/__generated__/models/expert";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { InstallWorkflowPicker } from "@/components/molecules/InstallWorkflowPicker/InstallWorkflowPicker";
import { cn } from "@/lib/utils";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { EmptyTeamState } from "./components/EmptyTeamState";
import { SectionHeading } from "./components/ExpertsSection";
import { ExpertChatDrawer } from "./components/ExpertChatDrawer/ExpertChatDrawer";
import { ExpertTeamCard } from "./components/ExpertTeamCard/ExpertTeamCard";
import { OwnExpertRow } from "./components/OwnExpertRow";
import { SetupNeeded } from "./components/SetupNeeded/SetupNeeded";
import { SoulDrawer } from "./components/SoulDrawer/SoulDrawer";
import { TeamSoulDrawer } from "./components/SoulDrawer/TeamSoulDrawer";
import { UnsavedSoulLine } from "./components/SoulDrawer/UnsavedSoulLine";
import { getFilterLabel } from "./components/TeamRoster/TeamFilterMenu";
import { TeamHeaderActions } from "./components/TeamHeaderActions";
import { TeamPageHeader } from "./components/TeamPageHeader/TeamPageHeader";
import { TeamRoster } from "./components/TeamRoster/TeamRoster";
import { TeamRosterToolbar } from "./components/TeamRoster/TeamRosterToolbar";
import { useTeamRosterView } from "./components/TeamRoster/useTeamRosterView";
import {
  filterTeamExperts,
  isOwnOnlyFilter,
} from "./components/TeamSection/helpers";
import { TeamSection } from "./components/TeamSection/TeamSection";
import { useTeamPage } from "./useTeamPage";

const MAIN_CLASS =
  "mx-auto min-h-screen w-full max-w-[1180px] space-y-5 px-4 pb-16 pt-6 duration-500 sm:px-8 md:px-12 animate-in fade-in slide-in-from-bottom-2 fill-mode-both motion-reduce:animate-none";

export default function TeamPage() {
  const {
    hiredExperts,
    schedulesForExpert,
    isLoading,
    isError,
    refetch,
    installWorkflow,
    pickerExpertId,
    closeWorkflowPicker,
    soulExpert,
    teamSoulExpert,
    canEditTeamSoul,
    openSoulID,
    soulDrawerKey,
    openSoul,
    closeSoul,
    chatTarget,
    isChatSoulWaiting,
    chatDrawerKey,
    openChat,
    closeChat,
    company,
    ownSentence,
    teamSection,
    offReason,
    chatOffReason,
    isRows,
    isSearchShown,
    searchToggle,
  } = useTeamPage();
  const words = useExpertsLabels();
  const chatExpertID = chatTarget?.expertId;
  const roster = useTeamRosterView({
    experts: hiredExperts,
    schedulesForExpert,
  });

  const companyName = company?.name ?? null;
  const visibleTeamExperts = filterTeamExperts({
    experts: teamSection.experts,
    query: roster.query,
    filter: roster.filter,
  });
  const ownOnlyFilter = isOwnOnlyFilter(roster.filter)
    ? getFilterLabel(roster.filter)
    : null;
  const isEmpty = !isLoading && !isError && hiredExperts.length === 0;
  const empty = isEmpty ? (
    <EmptyTeamState companyName={companyName} offReason={offReason} />
  ) : null;

  function renderExpert(expert: Expert) {
    if (isRows) {
      return (
        <OwnExpertRow
          key={expert.id}
          expert={expert}
          offReason={offReason}
          chatOffReason={chatOffReason}
          onChat={openChat}
        />
      );
    }
    return (
      <ExpertTeamCard
        key={expert.id}
        expert={expert}
        schedules={schedulesForExpert(expert)}
        isInCompany={company !== null}
        offReason={offReason}
        chatOffReason={chatOffReason}
        onInstallWorkflow={installWorkflow}
        isSoulOpen={openSoulID === expert.id}
        onEditSoul={openSoul}
        onChat={openChat}
      />
    );
  }

  return (
    <div className="flex w-full">
      <OrganizationTabTitle page="Experts" />
      <main className={cn(MAIN_CLASS, "min-w-0 flex-1")}>
        <TeamPageHeader
          experts={hiredExperts}
          companyName={companyName}
          actions={
            <TeamHeaderActions
              offReason={offReason}
              onHire={teamSection.chooseHire}
              search={
                searchToggle && {
                  isOpen: searchToggle.isOpen,
                  onToggle: () => {
                    // Folded away, a search must not go on narrowing the list.
                    roster.reset();
                    searchToggle.onToggle();
                  },
                }
              }
            />
          }
        />

        {offReason ? <PlanLine startsOnSaved /> : null}

        {isError ? (
          <ErrorCard
            context={words.rosterErrorContext}
            hint={words.rosterFailed}
            onRetry={() => refetch()}
          />
        ) : null}

        {/* What narrows the list stays in sight, whatever the width. */}
        {isSearchShown || roster.isNarrowed ? (
          <TeamRosterToolbar
            query={roster.query}
            onQueryChange={roster.setQuery}
            filter={roster.filter}
            onFilterChange={roster.setFilter}
          />
        ) : null}

        <div className="space-y-6">
          <SetupNeeded />
          <TeamRoster
            isLoading={isLoading}
            isError={isError}
            experts={hiredExperts}
            visibleExperts={roster.visibleExperts}
            isNarrowed={roster.isNarrowed}
            isTeamShown={teamSection.team !== null || teamSection.isUnknown}
            heading={
              company && !isError ? (
                <SectionHeading
                  title="Yours"
                  count={
                    roster.isNarrowed
                      ? roster.visibleExperts.length
                      : hiredExperts.length + 1
                  }
                  sentence={ownSentence}
                />
              ) : null
            }
            empty={company ? empty : null}
            companyName={companyName}
            chatOffReason={chatOffReason}
            isRows={isRows}
            schedulesForExpert={schedulesForExpert}
            renderExpert={renderExpert}
            onAutopilotChat={() => openChat(null)}
          />

          {company && teamSection.team ? (
            <TeamSection
              company={company}
              team={teamSection.team}
              section={teamSection}
              visibleExperts={visibleTeamExperts}
              isNarrowed={roster.isNarrowed}
              ownOnlyFilter={ownOnlyFilter}
              openSoulID={openSoulID}
              onEditSoul={(expert) => openSoul(expert.id)}
              offReason={offReason}
              isRows={isRows}
            />
          ) : null}

          {company ? null : empty}
        </div>

        <InstallWorkflowPicker
          mode="pick-workflow"
          expertId={pickerExpertId ?? undefined}
          open={pickerExpertId !== null}
          onClose={closeWorkflowPicker}
        />
      </main>

      <SoulDrawer key={soulDrawerKey} expert={soulExpert} onClose={closeSoul} />
      <TeamSoulDrawer
        key={`team-${soulDrawerKey}`}
        expert={teamSoulExpert}
        canEdit={canEditTeamSoul}
        onClose={closeSoul}
      />
      <ExpertChatDrawer
        target={chatTarget}
        threadKey={chatDrawerKey}
        onClose={closeChat}
        resumeLatest={false}
        notice={
          chatExpertID && isChatSoulWaiting ? (
            <UnsavedSoulLine
              expertName={chatTarget.name}
              onBack={() => openSoul(chatExpertID)}
            />
          ) : null
        }
      />
    </div>
  );
}
