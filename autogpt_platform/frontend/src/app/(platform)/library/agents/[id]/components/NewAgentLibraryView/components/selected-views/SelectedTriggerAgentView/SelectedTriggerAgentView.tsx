"use client";

import {
  getGetV2ListTriggerAgentsQueryKey,
  useGetV2ListTriggerAgents,
} from "@/app/api/__generated__/endpoints/library/library";
import {
  getGetV1ListExecutionSchedulesForAGraphQueryKey,
  useGetV1ListExecutionSchedulesForAGraph,
} from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import {
  getTenantRequestInit,
  getTeamScopedQueryKey,
} from "@/components/contextual/TeamPicker/helpers";
import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { humanizeCronExpression } from "@/lib/cron-expression-utils";
import { useUserTimezone } from "@/lib/hooks/useUserTimezone";
import {
  formatInTimezone,
  getTimezoneDisplayName,
  getViewerTimezone,
} from "@/lib/timezone-utils";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { pausedUntil } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { LoadingSelectedContent } from "../LoadingSelectedContent";
import { RunDetailCard } from "../RunDetailCard/RunDetailCard";
import { SelectedViewLayout } from "../SelectedViewLayout";
import { SelectedTriggerAgentActions } from "./SelectedTriggerAgentActions";

interface Props {
  agent: LibraryAgent;
  triggerAgentId: string;
  onClearSelectedRun?: () => void;
  banner?: React.ReactNode;
}

export function SelectedTriggerAgentView({
  agent,
  triggerAgentId,
  onClearSelectedRun,
  banner,
}: Props) {
  const organizationId = agent.organization_id ?? null;
  const teamId = agent.team_id ?? null;
  const { data, isLoading, error } = useGetV2ListTriggerAgents(agent.id, {
    request: getTenantRequestInit(organizationId, teamId),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV2ListTriggerAgentsQueryKey(agent.id),
        organizationId,
        teamId,
      ),
      select: okData,
    },
  });

  const triggerAgent = data?.find((t) => t.id === triggerAgentId);

  const {
    data: schedules,
    isLoading: isSchedulesLoading,
    error: schedulesError,
  } = useGetV1ListExecutionSchedulesForAGraph(triggerAgent?.graph_id || "", {
    request: getTenantRequestInit(organizationId, teamId),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetV1ListExecutionSchedulesForAGraphQueryKey(
          triggerAgent?.graph_id || "",
        ),
        organizationId,
        teamId,
      ),
      enabled: !!triggerAgent?.graph_id,
      select: okData,
    },
  });

  const viewerTimezone = getViewerTimezone(useUserTimezone());
  const schedule = schedules?.[0];
  const { stoppedPlan, orgName } = useOrgWork(organizationId);

  if (error || schedulesError) {
    const queryError = error ?? schedulesError;
    const message =
      queryError instanceof Error
        ? queryError.message
        : queryError != null
          ? String(queryError)
          : "Failed to load trigger data";
    return <ErrorCard responseError={{ message }} context="trigger workflow" />;
  }

  if (isLoading || !data) {
    return <LoadingSelectedContent agent={agent} />;
  }

  if (!triggerAgent) {
    return (
      <SelectedViewLayout agent={agent} banner={banner}>
        <RunDetailCard title="Trigger not found">
          <Text variant="body" tone="muted">
            This trigger workflow no longer exists.
          </Text>
        </RunDetailCard>
      </SelectedViewLayout>
    );
  }

  return (
    <div className="flex h-full w-full gap-4">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <SelectedViewLayout agent={agent} banner={banner}>
          <div className="flex flex-col gap-4">
            <PlanLine
              organizationID={organizationId}
              place={schedule ? "schedule" : "page"}
              className="px-4"
            />
            <RunDetailCard title={triggerAgent.name}>
              <div className="flex flex-col gap-3">
                {triggerAgent.description ? (
                  <Text variant="body">{triggerAgent.description}</Text>
                ) : (
                  <Text variant="body" tone="muted">
                    No description.
                  </Text>
                )}
                <Text variant="small" tone="muted">
                  Trigger workflows run on a schedule and execute this workflow
                  when their conditions are met. Edit them in the builder to
                  change what they do.
                </Text>
              </div>
            </RunDetailCard>

            {schedule && (
              <RunDetailCard title="Schedule">
                <div className="flex flex-col gap-6">
                  {schedule.graph_version !== triggerAgent.graph_version && (
                    <div className="rounded-md bg-warning-surface px-3 py-2">
                      <Text variant="small" tone="warning">
                        This schedule is running version{" "}
                        {schedule.graph_version} of the trigger workflow, but
                        the latest version is {triggerAgent.graph_version}. Ask
                        your expert to recreate the schedule to pick up your
                        latest edits.
                      </Text>
                    </div>
                  )}
                  <div className="flex flex-col gap-1.5">
                    <Text variant="large" weight="medium">
                      Recurrence
                    </Text>
                    <div className="flex items-center gap-3">
                      <Text variant="body" as="span">
                        {humanizeCronExpression(schedule.cron)}
                      </Text>{" "}
                      <Text variant="body" as="span" tone="muted">
                        &middot;
                      </Text>{" "}
                      <Text variant="body" as="span" tone="muted">
                        {getTimezoneDisplayName(schedule.timezone || "UTC")}
                      </Text>
                    </div>
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <Text variant="large" weight="medium">
                      Next run
                    </Text>
                    {stoppedPlan ? (
                      <Text variant="body">
                        {pausedUntil(stoppedPlan, orgName)}
                      </Text>
                    ) : (
                      <div className="flex items-center gap-3">
                        <Text variant="body" as="span">
                          {formatInTimezone(
                            schedule.next_run_time,
                            viewerTimezone,
                            {
                              year: "numeric",
                              month: "long",
                              day: "numeric",
                              hour: "2-digit",
                              minute: "2-digit",
                              hour12: false,
                            },
                          )}
                        </Text>{" "}
                        <Text variant="body" as="span" tone="muted">
                          &middot;
                        </Text>{" "}
                        <Text variant="body" as="span" tone="muted">
                          {getTimezoneDisplayName(viewerTimezone)}
                        </Text>
                      </div>
                    )}
                  </div>
                </div>
              </RunDetailCard>
            )}

            {!schedule && !isSchedulesLoading && (
              <RunDetailCard title="Schedule">
                <Text variant="body" tone="muted">
                  No schedule configured for this trigger workflow.
                </Text>
              </RunDetailCard>
            )}
          </div>
        </SelectedViewLayout>
      </div>
      <div className="-mt-2 max-w-[3.75rem] flex-shrink-0">
        <SelectedTriggerAgentActions
          parentAgent={agent}
          triggerAgent={triggerAgent}
          onDeleted={onClearSelectedRun}
        />
      </div>
    </div>
  );
}
