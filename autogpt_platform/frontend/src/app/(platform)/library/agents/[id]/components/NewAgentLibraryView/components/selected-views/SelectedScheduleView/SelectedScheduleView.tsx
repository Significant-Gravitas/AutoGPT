"use client";

import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { SchedulesUnavailableNotice } from "@/components/contextual/SchedulesUnavailableNotice/SchedulesUnavailableNotice";
import { humanizeCronExpression } from "@/lib/cron-expression-utils";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { useUserTimezone } from "@/lib/hooks/useUserTimezone";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import {
  formatInTimezone,
  getTimezoneDisplayName,
  getViewerTimezone,
} from "@/lib/timezone-utils";
import { AgentInputsReadOnly } from "../../modals/AgentInputsReadOnly/AgentInputsReadOnly";
import { LoadingSelectedContent } from "../LoadingSelectedContent";
import { RunDetailCard } from "../RunDetailCard/RunDetailCard";
import { RunDetailHeader } from "../RunDetailHeader/RunDetailHeader";
import { SelectedViewLayout } from "../SelectedViewLayout";
import { SelectedScheduleActions } from "./components/SelectedScheduleActions/SelectedScheduleActions";
import { SkippedRunsNotice } from "./components/SkippedRunsNotice/SkippedRunsNotice";
import { useSelectedScheduleView } from "./useSelectedScheduleView";

interface Props {
  agent: LibraryAgent;
  scheduleId: string;
  onScheduleDeleted?: (deletedScheduleId: string) => void;
  onSelectRun?: (id: string) => void;
  banner?: React.ReactNode;
}

export function SelectedScheduleView({
  agent,
  scheduleId,
  onScheduleDeleted,
  onSelectRun,
  banner,
}: Props) {
  const { schedule, unavailable, error } = useSelectedScheduleView(
    agent.graph_id,
    scheduleId,
    agent.organization_id ?? null,
    agent.team_id ?? null,
  );

  const viewerTimezone = getViewerTimezone(useUserTimezone());
  const scheduleTimezone = schedule?.timezone || "UTC";
  const { user } = useAuth();
  const organizationID =
    schedule?.organization_id ?? agent.organization_id ?? null;
  const { stoppedPlan, orgName } = useOrgWork(organizationID);

  const breakpoint = useBreakpoint();
  const isLgScreenUp = isLargeScreen(breakpoint);

  if (unavailable) {
    return (
      <SelectedViewLayout agent={agent} banner={banner}>
        <SchedulesUnavailableNotice />
      </SelectedViewLayout>
    );
  }

  if (error) {
    return (
      <ErrorCard
        responseError={
          error
            ? {
                message: String(
                  (error as unknown as { message?: string })?.message ||
                    "Failed to load schedule",
                ),
              }
            : undefined
        }
        httpError={
          (error as any)?.status
            ? {
                status: (error as any).status,
                statusText: (error as any).statusText,
              }
            : undefined
        }
        context="schedule"
      />
    );
  }

  // Until the list holds the schedule: while it loads, while it is read again
  // after the schedule was made, and before the page drops one that is gone.
  if (!schedule) {
    return <LoadingSelectedContent agent={agent} />;
  }

  return (
    <div className="flex h-full w-full gap-4">
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <SelectedViewLayout agent={agent} banner={banner}>
          <div className="flex flex-col gap-4">
            <div className="flex w-full flex-col gap-0">
              <RunDetailHeader
                agent={agent}
                run={undefined}
                isSchedulePaused={stoppedPlan !== null}
                scheduleRecurrence={`${humanizeCronExpression(schedule.cron || "")} · ${getTimezoneDisplayName(scheduleTimezone)}`}
              />
              {!isLgScreenUp ? (
                <div className="mt-4">
                  <SelectedScheduleActions
                    agent={agent}
                    scheduleId={schedule.id}
                    schedule={schedule}
                    canDelete={schedule.user_id === user?.id}
                    onDeleted={onScheduleDeleted}
                    onSelectRun={onSelectRun}
                  />
                </div>
              ) : null}
            </div>

            <PlanLine
              organizationID={organizationID}
              place="schedule"
              className="px-4"
            />

            {schedule.skipped_runs ? (
              <SkippedRunsNotice
                skippedRuns={schedule.skipped_runs}
                timezone={viewerTimezone}
                forExpert={Boolean(schedule.expert_id)}
              />
            ) : null}

            {/* Schedule Section */}
            <div id="schedule" className="scroll-mt-4">
              <RunDetailCard title="Schedule">
                <div className="relative flex flex-col gap-8">
                  <div className="flex flex-col gap-1.5">
                    <Text variant="large" weight="medium">
                      Name
                    </Text>
                    <Text variant="body">{schedule.name}</Text>
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <Text variant="large" weight="medium">
                      Recurrence
                    </Text>
                    <div className="flex items-center gap-3">
                      <Text variant="body" as="span">
                        {humanizeCronExpression(schedule.cron)}
                      </Text>{" "}
                      <Text variant="body" as="span" tone="muted">
                        •
                      </Text>{" "}
                      <Text variant="body" as="span" tone="muted">
                        {getTimezoneDisplayName(scheduleTimezone)}
                      </Text>
                    </div>
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <Text variant="large" weight="medium">
                      Next run
                    </Text>
                    {stoppedPlan ? (
                      <Text variant="body">
                        {stoppedPlan.state === "ended"
                          ? "Paused until the plan is renewed"
                          : `Paused until ${orgName} has a plan`}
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
                          •
                        </Text>{" "}
                        <Text variant="body" as="span" tone="muted">
                          {getTimezoneDisplayName(viewerTimezone)}
                        </Text>
                      </div>
                    )}
                  </div>
                </div>
              </RunDetailCard>
            </div>

            {/* Input Section */}
            <div id="input" className="scroll-mt-4">
              <RunDetailCard title="Your input">
                <div className="relative">
                  <AgentInputsReadOnly
                    agent={agent}
                    inputs={schedule.input_data}
                    credentialInputs={schedule.input_credentials}
                  />
                </div>
              </RunDetailCard>
            </div>
          </div>
        </SelectedViewLayout>
      </div>
      {isLgScreenUp ? (
        <div className="max-w-[3.75rem] flex-shrink-0">
          <SelectedScheduleActions
            agent={agent}
            scheduleId={schedule.id}
            schedule={schedule}
            canDelete={schedule.user_id === user?.id}
            onDeleted={onScheduleDeleted}
            onSelectRun={onSelectRun}
          />
        </div>
      ) : null}
    </div>
  );
}
