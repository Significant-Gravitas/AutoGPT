import { usePausedUntil } from "@/app/(platform)/components/PlanLine/usePausedUntil";
import { useDeleteV1DeleteExecutionSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { useRelativeTime } from "@/components/atoms/RelativeTime/useRelativeTime";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { getBuilderHref } from "@/services/org-team/builder";

interface Args {
  schedule: GraphExecutionJobInfo;
}

export function useGraphScheduleListItem({ schedule }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const [isViewOpen, setIsViewOpen] = useState(false);

  const { mutateAsync: deleteSchedule, isPending: isDeleting } =
    useDeleteV1DeleteExecutionSchedule({
      request: getTenantRequestInit(schedule.organization_id, schedule.team_id),
    });

  const planPause = usePausedUntil(schedule.organization_id);
  // One paused by itself stays "Paused": a plan wouldn't start it again.
  const pausedByPlan = schedule.next_run_time ? planPause : null;
  const nextRunDate = schedule.next_run_time
    ? new Date(schedule.next_run_time)
    : null;
  const nextRunRelative = useRelativeTime(nextRunDate);
  // One source of truth: the row prefixes it, the View dialog shows it bare.
  const nextRunValue =
    pausedByPlan ??
    (nextRunRelative
      ? nextRunRelative
      : schedule.next_run_time
        ? "Pending"
        : "Paused");
  const nextRunLabel =
    nextRunRelative && !pausedByPlan ? `Next ${nextRunRelative}` : nextRunValue;
  const nextRunTitle = pausedByPlan
    ? undefined
    : nextRunDate
      ? nextRunDate.toString()
      : schedule.cron
        ? "Ask Otto to resume this schedule in chat."
        : undefined;

  const recurrenceLabel = schedule.cron
    ? safeHumanizeCronExpression(schedule.cron)
    : "Runs once";

  const agentLabel =
    schedule.agent_name || schedule.name || "Scheduled workflow";
  const agentHref = getBuilderHref({
    graphId: schedule.graph_id,
    graphVersion: schedule.graph_version,
    organizationId: schedule.organization_id ?? null,
    teamId: schedule.team_id ?? null,
  });

  function openDelete() {
    setIsDeleteOpen(true);
  }
  function closeDelete(open: boolean) {
    setIsDeleteOpen(open);
  }
  function openView() {
    setIsViewOpen(true);
  }
  function closeView(open: boolean) {
    setIsViewOpen(open);
  }

  async function handleDelete() {
    try {
      await deleteSchedule({ scheduleId: schedule.id });
      toast({ title: "Schedule deleted" });
      setIsDeleteOpen(false);
      invalidateAllScheduleQueries(queryClient, schedule.graph_id);
    } catch (error) {
      toast({
        title: "Failed to delete schedule",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    }
  }

  return {
    nextRunLabel,
    nextRunValue,
    nextRunTitle,
    recurrenceLabel,
    agentLabel,
    agentHref,
    isDeleteOpen,
    openDelete,
    closeDelete,
    isDeleting,
    handleDelete,
    isViewOpen,
    openView,
    closeView,
  };
}
