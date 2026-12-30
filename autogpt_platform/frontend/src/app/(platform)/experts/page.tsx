"use client";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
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
    soulDrawerKey,
    openSoul,
    closeSoul,
    chatTarget,
    chatDrawerKey,
    openChat,
    closeChat,
    company,
    ownSentence,
    teamSection,
    isReadOnly,
    isRows,
    isSearchShown,
    searchToggle,
  } = useTeamPage();
  const words = useExpertsLabels();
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
  // Then nobody knows whether one of them matches.
  const isTeamMissing = teamSection.isError && !teamSection.permissions;
  const isTeamShown =
    teamSection.team !== null &&
    (!roster.isNarrowed ||
      isTeamMissing ||
      ownOnlyFilter !== null ||
      visibleTeamExperts.length > 0);
  const isEmpty = !isLoading && !isError && hiredExperts.length === 0;
  const empty = isEmpty ? (
    <EmptyTeamState companyName={companyName} isReadOnly={isReadOnly} />
  ) : null;

  function renderExpert(expert: Expert) {
    if (isRows) {
      return (
        <OwnExpertRow
          key={expert.id}
          expert={expert}
          isReadOnly={isReadOnly}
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
        isReadOnly={isReadOnly}
        onInstallWorkflow={installWorkflow}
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
              isReadOnly={isReadOnly}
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
            isTeamShown={isTeamShown}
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
            isReadOnly={isReadOnly}
            isRows={isRows}
            schedulesForExpert={schedulesForExpert}
            renderExpert={renderExpert}
            onAutopilotChat={() => openChat(null)}
          />

          {company && teamSection.team && isTeamShown ? (
            <TeamSection
              company={company}
              team={teamSection.team}
              section={teamSection}
              visibleExperts={visibleTeamExperts}
              ownOnlyFilter={ownOnlyFilter}
              onEditSoul={(expert) => openSoul(expert.id)}
              isReadOnly={isReadOnly}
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
        canEdit
        onClose={closeSoul}
      />
      <ExpertChatDrawer
        target={chatTarget}
        threadKey={chatDrawerKey}
        onClose={closeChat}
        resumeLatest={false}
      />
    </div>
  );
}
