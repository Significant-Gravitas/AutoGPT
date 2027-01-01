"use client";

import { Button } from "@/components/atoms/Button/Button";
import { PublishAgentModal } from "@/components/contextual/PublishAgentModal/PublishAgentModal";
import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { PlanLineShownContext } from "@/app/(platform)/components/PlanLine/PlanLineShownContext";
import { Breadcrumbs } from "@/components/molecules/Breadcrumbs/Breadcrumbs";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { cn } from "@/lib/utils";
import { useMemo, useState } from "react";
import { AgentVersionChangelog } from "./components/AgentVersionChangelog";
import { AgentSettingsModal } from "./components/modals/AgentSettingsModal/AgentSettingsModal";
import { RunAgentModal } from "./components/modals/RunAgentModal/RunAgentModal";
import { AgentRunsLoading } from "./components/other/AgentRunsLoading";
import { EmptySchedules } from "./components/other/EmptySchedules";
import { EmptyTasks } from "./components/other/EmptyTasks";
import { SchedulesUnavailableNotice } from "@/components/contextual/SchedulesUnavailableNotice/SchedulesUnavailableNotice";
import { EmptyTemplates } from "./components/other/EmptyTemplates";
import { EmptyTriggers } from "./components/other/EmptyTriggers";
import { MarketplaceBanners } from "./components/other/MarketplaceBanners";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { SectionWrap } from "./components/other/SectionWrap";
import { TriggerNotFound } from "./components/other/TriggerNotFound";
import { LoadingSelectedContent } from "./components/selected-views/LoadingSelectedContent";
import { SelectedRunView } from "./components/selected-views/SelectedRunView/SelectedRunView";
import { SelectedScheduleView } from "./components/selected-views/SelectedScheduleView/SelectedScheduleView";
import { SelectedTemplateView } from "./components/selected-views/SelectedTemplateView/SelectedTemplateView";
import { SelectedTriggerAgentView } from "./components/selected-views/SelectedTriggerAgentView/SelectedTriggerAgentView";
import { SelectedTriggerView } from "./components/selected-views/SelectedTriggerView/SelectedTriggerView";
import { splitPresetInputs } from "./components/selected-views/SelectedTriggerView/helpers";
import { SelectedViewLayout } from "./components/selected-views/SelectedViewLayout";
import { SidebarRunsList } from "./components/sidebar/SidebarRunsList/SidebarRunsList";
import {
  AGENT_LIBRARY_SECTION_PADDING_X,
  isNewAgentTaskDisabled,
} from "./helpers";
import { useLineByButton } from "./hooks/useLineByButton";
import { useMarketplaceUpdate } from "./hooks/useMarketplaceUpdate";
import { RunPlaceProvider } from "@/components/contextual/CredentialsInput/run-place/RunPlaceProvider";
import { useNewAgentLibraryView } from "./useNewAgentLibraryView";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { useOrgWork } from "@/services/org-team/useOrgWork";

export function NewAgentLibraryView() {
  const view = useNewAgentLibraryView();
  return (
    <RunPlaceProvider
      organizationID={view.agent?.organization_id}
      teamID={view.agent?.team_id}
      trigger={view.agent?.trigger_setup_info}
    >
      <LibraryView view={view} />
    </RunPlaceProvider>
  );
}

interface Props {
  view: ReturnType<typeof useNewAgentLibraryView>;
}

function LibraryView({ view }: Props) {
  const {
    agent,
    ready,
    activeTemplate,
    isTemplateLoading,
    error,
    hasAnyItems,
    schedulesUnavailable,
    activeItemId,
    selectedTriggerKind,
    retryTriggerLists,
    sidebarLoading,
    sidebarHasError,
    activeTab,
    setActiveTab,
    handleSelectRun,
    handleCountsChange,
    handleClearSelectedRun,
    handleItemDeleted,
    onRunInitiated,
    onTriggerSetup,
    onScheduleCreated,
  } = view;

  const {
    hasAgentMarketplaceUpdate,
    hasMarketplaceUpdate,
    latestMarketplaceVersion,
    isUpdating,
    modalOpen,
    setModalOpen,
    handlePublishUpdate,
    handleUpdateToLatest,
  } = useMarketplaceUpdate({ agent });

  const [changelogOpen, setChangelogOpen] = useState(false);
  const { offReason } = useOrgWork(agent?.organization_id ?? null);
  const { isLineByButton, setIsLineInView } = useLineByButton(!!activeItemId);

  // A triggered preset whose webhook was detached is filed under Templates, so
  // its stored inputs can still carry the trigger node's mask. Memoised because
  // the run modal resets its form whenever these references change.
  const activeTemplateInputs = useMemo(
    () => splitPresetInputs(activeTemplate?.inputs),
    [activeTemplate?.inputs],
  );

  const newTaskButton = (
    <Button
      variant="outline"
      size="small"
      className="w-full"
      disabled={
        offReason !== null ||
        isNewAgentTaskDisabled({
          sidebarLoading,
          sidebarHasError,
          isTemplateLoading,
          activeTab,
        })
      }
    >
      <Icon icon={PlusSignIcon} size={16} /> New workflow task
    </Button>
  );

  function renderBanners() {
    return (
      <MarketplaceBanners
        hasUpdate={!!hasMarketplaceUpdate}
        latestVersion={latestMarketplaceVersion}
        hasUnpublishedChanges={!!hasAgentMarketplaceUpdate}
        currentVersion={agent?.graph_version}
        isUpdating={isUpdating}
        onUpdate={handleUpdateToLatest}
        onPublish={handlePublishUpdate}
        publishOffReason={offReason}
        onViewChanges={() => setChangelogOpen(true)}
      />
    );
  }

  function renderPublishAgentModal() {
    if (!modalOpen || !agent) return null;

    return (
      <PublishAgentModal
        targetState={{
          isOpen: true,
          step: "info",
          submissionData: null,
        }}
        preSelectedAgentId={agent.graph_id}
        preSelectedAgentVersion={agent.graph_version}
        preSelectedOrganizationId={agent.organization_id ?? null}
        preSelectedTeamId={agent.team_id ?? null}
        onStateChange={(state) => {
          if (!state.isOpen) {
            setModalOpen(false);
          }
        }}
      />
    );
  }

  function renderVersionChangelog() {
    if (!agent) return null;

    return (
      <AgentVersionChangelog
        agent={agent}
        isOpen={changelogOpen}
        onClose={() => setChangelogOpen(false)}
      />
    );
  }

  function renderSelectedTrigger(selectedItemId: string) {
    if (!agent) return null;

    switch (selectedTriggerKind) {
      case "trigger-agent":
        return (
          <SelectedTriggerAgentView
            agent={agent}
            triggerAgentId={selectedItemId}
            onClearSelectedRun={handleClearSelectedRun}
            banner={renderBanners()}
          />
        );
      case "webhook-trigger":
        return (
          <SelectedTriggerView
            agent={agent}
            triggerId={selectedItemId}
            onClearSelectedRun={handleClearSelectedRun}
            banner={renderBanners()}
          />
        );
      case "loading":
        return <LoadingSelectedContent agent={agent} />;
      case "error":
        return (
          <SelectedViewLayout agent={agent} banner={renderBanners()}>
            <ErrorCard
              responseError={{
                message:
                  "Could not load this workflow's triggers. Check your connection and try again.",
              }}
              context="triggers"
              onRetry={retryTriggerLists}
            />
          </SelectedViewLayout>
        );
      case "not-found":
        return (
          <TriggerNotFound
            agent={agent}
            banner={renderBanners()}
            onClearSelection={handleClearSelectedRun}
          />
        );
      default:
        return null;
    }
  }

  if (error) {
    return (
      <ErrorCard
        isSuccess={false}
        responseError={error || undefined}
        context="workflow"
        onRetry={() => window.location.reload()}
      />
    );
  }

  if (!ready || !agent) {
    return <AgentRunsLoading />;
  }

  // Keep the selected-content layout while an item is selected — even with
  // zero listable items — so a stale selection can show its not-found state.
  if (
    !sidebarLoading &&
    !hasAnyItems &&
    !schedulesUnavailable &&
    !activeItemId
  ) {
    return (
      <>
        <div className="flex h-full flex-col">
          <div className="mx-6 flex flex-col pt-4">
            {renderBanners()}
            <div className="flex items-start justify-between gap-2 md:items-center">
              <div className="min-w-0 [overflow-wrap:anywhere]">
                <Breadcrumbs
                  items={[
                    { name: "My Library", link: "/library" },
                    {
                      name: agent.name,
                      link: getLibraryAgentHref(
                        agent.id,
                        agent.organization_id ?? null,
                        agent.team_id ?? null,
                      ),
                    },
                  ]}
                />
              </div>
              <div className="shrink-0 max-md:-my-2 max-md:-mr-2">
                <AgentSettingsModal agent={agent} />
              </div>
            </div>
          </div>
          <div className="flex min-h-0 flex-1">
            <EmptyTasks
              agent={agent}
              hasPlanLine
              onRun={onRunInitiated}
              onTriggerSetup={onTriggerSetup}
              onScheduleCreated={onScheduleCreated}
            />
          </div>
        </div>
        {renderPublishAgentModal()}
        {renderVersionChangelog()}
      </>
    );
  }

  return (
    <>
      {/* The detail panel sits next to the app sidebar, the runs list is a
          fixed column on the right, and both panels own their scroll on
          desktop (h-svh + minmax rows). Children's mb-3 would overflow the
          viewport-sized rows. */}
      <div className="grid h-full w-full min-w-0 grid-cols-1 gap-4 px-4 pt-3 pb-3 lg:h-svh lg:grid-cols-[minmax(0,1fr)_340px] lg:grid-rows-[minmax(0,1fr)] lg:[&>*]:mb-0">
        <SectionWrap className="mb-3 block lg:order-2 lg:flex lg:min-h-0 lg:flex-col">
          <div
            className={cn(
              "border-b border-separator pb-5",
              AGENT_LIBRARY_SECTION_PADDING_X,
            )}
          >
            {offReason ? (
              <ReadOnlyReasonTooltip reason={offReason} className="w-full">
                {newTaskButton}
              </ReadOnlyReasonTooltip>
            ) : null}
            {/* Kept while the button is off: what is typed in an open form stays. */}
            <RunAgentModal
              triggerSlot={offReason ? undefined : newTaskButton}
              agent={agent}
              onRunCreated={onRunInitiated}
              onScheduleCreated={onScheduleCreated}
              onTriggerSetup={onTriggerSetup}
              initialInputValues={activeTemplateInputs.inputs}
              initialTriggerConfigValues={activeTemplateInputs.triggerConfig}
              initialInputCredentials={activeTemplate?.credentials}
            />
            {isLineByButton ? (
              <PlanLine
                organizationID={agent.organization_id ?? null}
                className="mt-3"
              />
            ) : null}
          </div>

          <SidebarRunsList
            agent={agent}
            selectedRunId={activeItemId ?? undefined}
            onSelectRun={handleSelectRun}
            onClearSelectedRun={handleClearSelectedRun}
            onItemDeleted={handleItemDeleted}
            onTabChange={setActiveTab}
            onCountsChange={handleCountsChange}
          />
        </SectionWrap>

        <PlanLineShownContext value={setIsLineInView}>
          {activeItemId ? (
            activeTab === "scheduled" ? (
              <SelectedScheduleView
                agent={agent}
                scheduleId={activeItemId}
                onScheduleDeleted={handleItemDeleted}
                onSelectRun={(id) => handleSelectRun(id, "runs")}
                banner={renderBanners()}
              />
            ) : activeTab === "templates" ? (
              <SelectedTemplateView
                agent={agent}
                templateId={activeItemId}
                onClearSelectedRun={handleClearSelectedRun}
                onRunCreated={(execution) =>
                  handleSelectRun(execution.id, "runs")
                }
                onSwitchToRunsTab={() => setActiveTab("runs")}
                banner={renderBanners()}
              />
            ) : activeTab === "triggers" ? (
              renderSelectedTrigger(activeItemId)
            ) : (
              <SelectedRunView
                agent={agent}
                runId={activeItemId}
                onSelectRun={handleSelectRun}
                onScheduleCreated={onScheduleCreated}
                onClearSelectedRun={handleClearSelectedRun}
                banner={renderBanners()}
              />
            )
          ) : sidebarHasError ? (
            <SelectedViewLayout agent={agent} banner={renderBanners()}>
              <ErrorCard
                context="workflow tasks"
                hint="Use Try Again in the sidebar to reload your tasks."
              />
            </SelectedViewLayout>
          ) : sidebarLoading ? (
            <LoadingSelectedContent agent={agent} />
          ) : activeTab === "scheduled" ? (
            <SelectedViewLayout agent={agent} banner={renderBanners()}>
              {schedulesUnavailable ? (
                <SchedulesUnavailableNotice />
              ) : (
                <EmptySchedules />
              )}
            </SelectedViewLayout>
          ) : activeTab === "templates" ? (
            <SelectedViewLayout agent={agent} banner={renderBanners()}>
              <EmptyTemplates />
            </SelectedViewLayout>
          ) : activeTab === "triggers" ? (
            <SelectedViewLayout agent={agent} banner={renderBanners()}>
              <EmptyTriggers />
            </SelectedViewLayout>
          ) : (
            <SelectedViewLayout agent={agent} banner={renderBanners()}>
              <EmptyTasks
                agent={agent}
                onRun={onRunInitiated}
                onTriggerSetup={onTriggerSetup}
                onScheduleCreated={onScheduleCreated}
              />
            </SelectedViewLayout>
          )}
        </PlanLineShownContext>
      </div>
      {renderPublishAgentModal()}
      {renderVersionChangelog()}
    </>
  );
}
