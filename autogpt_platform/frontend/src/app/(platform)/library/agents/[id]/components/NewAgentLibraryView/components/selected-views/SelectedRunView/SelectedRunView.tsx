"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { InformationTooltip } from "@/components/molecules/InformationTooltip/InformationTooltip";
import {
  ScrollableTabs,
  ScrollableTabsContent,
  ScrollableTabsList,
  ScrollableTabsTrigger,
} from "@/components/molecules/ScrollableTabs/ScrollableTabs";
import { PendingReviewsList } from "@/components/organisms/PendingReviewsList/PendingReviewsList";
import { usePendingReviewsForExecution } from "@/hooks/usePendingReviews";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useEffect, useState } from "react";
import { AgentInputsReadOnly } from "../../modals/AgentInputsReadOnly/AgentInputsReadOnly";
import { LoadingSelectedContent } from "../LoadingSelectedContent";
import { RunDetailCard } from "../RunDetailCard/RunDetailCard";
import { RunDetailHeader } from "../RunDetailHeader/RunDetailHeader";
import { SelectedViewLayout } from "../SelectedViewLayout";
import { RunFailures } from "./components/RunFailures/RunFailures";
import { RunOutputs } from "./components/RunOutputs";
import { RunSummary } from "./components/RunSummary";
import { SelectedRunActions } from "./components/SelectedRunActions/SelectedRunActions";
import { SelectedRunDialogs } from "./components/SelectedRunDialogs/SelectedRunDialogs";
import { useSelectedRunActions } from "./components/SelectedRunActions/useSelectedRunActions";
import { WebhookTriggerSection } from "./components/WebhookTriggerSection";
import { useSelectedRunView } from "./useSelectedRunView";

interface Props {
  agent: LibraryAgent;
  runId: string;
  onSelectRun?: (id: string) => void;
  onScheduleCreated?: (schedule: GraphExecutionJobInfo) => void;
  onClearSelectedRun?: () => void;
  banner?: React.ReactNode;
}

export function SelectedRunView({
  agent,
  runId,
  onSelectRun,
  onScheduleCreated,
  onClearSelectedRun,
  banner,
}: Props) {
  const { run, preset, isLoading, responseError, httpError } =
    useSelectedRunView(agent, runId);

  const [hasPlanLine, setHasPlanLine] = useState(false);
  const breakpoint = useBreakpoint();
  const isLgScreenUp = isLargeScreen(breakpoint);
  // The actions' buttons move between two places at the lg breakpoint, so
  // their state and dialogs live here: a dialog open as the window crosses it
  // stays open, with what was typed in it
  const runActions = useSelectedRunActions({
    agentGraphId: agent.graph_id,
    run,
    agent,
    onSelectRun,
  });

  const {
    pendingReviews,
    isLoading: reviewsLoading,
    refetch: refetchReviews,
  } = usePendingReviewsForExecution(
    runId,
    run?.organization_id ?? agent.organization_id ?? null,
    run?.team_id ?? agent.team_id ?? null,
  );

  useEffect(() => {
    if (run?.status === AgentExecutionStatus.REVIEW && runId) {
      refetchReviews();
    }
  }, [run?.status, runId, refetchReviews]);

  // The line is about the workflow's organization, the answers need the plan of
  // the run's.
  const isToldByLine =
    hasPlanLine && pendingReviews[0]?.organization_id === agent.organization_id;
  const withSummary = run?.stats?.activity_status;
  const withReviews = run?.status === AgentExecutionStatus.REVIEW;

  if (responseError || httpError) {
    return (
      <ErrorCard
        responseError={responseError ?? undefined}
        httpError={httpError ?? undefined}
        context="run"
      />
    );
  }

  if (isLoading && !run) {
    return <LoadingSelectedContent agent={agent} />;
  }

  return (
    <div className="flex h-full w-full gap-4">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <SelectedViewLayout agent={agent} banner={banner}>
          <div className="flex flex-col gap-4">
            <RunDetailHeader agent={agent} run={run} />
            <PlanLine
              className="px-4"
              // The workflow's, as for the actions: a rerun runs there.
              organizationID={agent.organization_id ?? null}
              onShownChange={setHasPlanLine}
            />

            {!isLgScreenUp ? (
              <SelectedRunActions
                agent={agent}
                run={run}
                actions={runActions}
                onClearSelectedRun={onClearSelectedRun}
              />
            ) : null}

            {preset &&
              agent.trigger_setup_info &&
              preset.webhook_id &&
              preset.webhook && (
                <WebhookTriggerSection
                  preset={preset}
                  triggerSetupInfo={agent.trigger_setup_info}
                />
              )}

            {run ? <RunFailures run={run} /> : null}

            <ScrollableTabs
              defaultValue={withReviews ? "reviews" : "output"}
              className="-mt-2 flex flex-col"
            >
              <ScrollableTabsList
                // oxlint-disable-next-line design-system/no-restyle -- the tab underline (border-b) spans this padding; a margin would shorten it
                className="px-4"
              >
                {withReviews && (
                  <ScrollableTabsTrigger value="reviews">
                    Reviews ({pendingReviews.length})
                  </ScrollableTabsTrigger>
                )}
                {withSummary && (
                  <ScrollableTabsTrigger value="summary">
                    Summary
                  </ScrollableTabsTrigger>
                )}
                <ScrollableTabsTrigger value="output">
                  Output
                </ScrollableTabsTrigger>
                <ScrollableTabsTrigger value="input">
                  Your input
                </ScrollableTabsTrigger>
              </ScrollableTabsList>
              <div className="my-6 flex flex-col gap-6">
                {/* Human-in-the-Loop Reviews Section */}
                {withReviews && (
                  <ScrollableTabsContent value="reviews">
                    <div className="scroll-mt-4">
                      <RunDetailCard>
                        {reviewsLoading ? (
                          <LoadingSpinner size="small" />
                        ) : pendingReviews.length > 0 ? (
                          <PendingReviewsList
                            reviews={pendingReviews}
                            onReviewComplete={refetchReviews}
                            planNote={isToldByLine ? null : undefined}
                            emptyMessage="No pending reviews for this execution"
                          />
                        ) : (
                          <Text variant="body" tone="body">
                            No pending reviews for this execution
                          </Text>
                        )}
                      </RunDetailCard>
                    </div>
                  </ScrollableTabsContent>
                )}

                {/* Summary Section */}
                {withSummary && (
                  <ScrollableTabsContent value="summary">
                    <div className="scroll-mt-4">
                      <RunDetailCard
                        title={
                          <div className="flex items-center gap-1">
                            <Text variant="lead" weight="semibold">
                              Summary
                            </Text>
                            <InformationTooltip
                              iconSize={20}
                              description="This AI-generated summary describes how the workflow handled your task. It's an experimental feature and may occasionally be inaccurate."
                            />
                          </div>
                        }
                      >
                        <RunSummary run={run} />
                      </RunDetailCard>
                    </div>
                  </ScrollableTabsContent>
                )}

                {/* Output Section */}
                <ScrollableTabsContent value="output">
                  <div className="scroll-mt-4">
                    <RunDetailCard title="Output">
                      {isLoading ? (
                        <div className="text-foreground-tertiary">
                          <LoadingSpinner />
                        </div>
                      ) : run && "outputs" in run ? (
                        <RunOutputs
                          outputs={run.outputs as Record<string, unknown[]>}
                          organizationId={
                            run.organization_id ?? agent.organization_id
                          }
                          teamId={run.team_id ?? agent.team_id}
                          hiddenFromReplay
                        />
                      ) : (
                        <Text variant="body" tone="secondary">
                          No output from this run.
                        </Text>
                      )}
                    </RunDetailCard>
                  </div>
                </ScrollableTabsContent>

                {/* Input Section */}
                <ScrollableTabsContent value="input">
                  <div id="input" className="scroll-mt-4">
                    <RunDetailCard
                      title={
                        <div className="flex items-center gap-1">
                          <Text variant="lead" weight="semibold">
                            Your input
                          </Text>
                          <InformationTooltip
                            iconSize={20}
                            description="This is the input that was provided to the workflow for running this task."
                          />
                        </div>
                      }
                    >
                      <AgentInputsReadOnly
                        agent={agent}
                        inputs={run?.inputs}
                        credentialInputs={run?.credential_inputs}
                      />
                    </RunDetailCard>
                  </div>
                </ScrollableTabsContent>
              </div>
            </ScrollableTabs>
          </div>
        </SelectedViewLayout>
      </div>
      {isLgScreenUp ? (
        <div className="max-w-[3.75rem] flex-shrink-0">
          <SelectedRunActions
            agent={agent}
            run={run}
            actions={runActions}
            onClearSelectedRun={onClearSelectedRun}
          />
        </div>
      ) : null}
      <SelectedRunDialogs
        organizationID={agent.organization_id ?? null}
        run={run}
        actions={runActions}
        onSelectRun={onSelectRun}
        onScheduleCreated={onScheduleCreated}
      />
    </div>
  );
}
