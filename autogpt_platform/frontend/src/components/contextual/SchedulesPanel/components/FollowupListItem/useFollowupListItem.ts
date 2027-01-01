import { useNextRun } from "@/app/(platform)/components/PlanLine/useNextRun";
import { useDeleteV1DeleteExecutionSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { CopilotTurnJobInfo } from "@/app/api/__generated__/models/copilotTurnJobInfo";
import { useRelativeTime } from "@/components/atoms/RelativeTime/useRelativeTime";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFollowup, formatNextRunTitle } from "./helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface Args {
  followup: CopilotTurnJobInfo;
}

export function useFollowupListItem({ followup }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const [isViewOpen, setIsViewOpen] = useState(false);

  const { mutateAsync: deleteSchedule, isPending: isDeleting } =
    useDeleteV1DeleteExecutionSchedule({
      request: getTenantRequestInit(followup.organization_id, followup.team_id),
    });

  const { messagePreview, sessionHref } = describeFollowup(followup);

  const nextRun = useRelativeTime(followup.next_run_time);
  const { paused, onlyIf } = useNextRun(followup.organization_id, {
    isChat: true,
    canBeOnce: !followup.cron,
  });
  const nextRunLabel =
    paused ?? (nextRun ? `Next ${nextRun}${onlyIf}` : "Pending");
  const nextRunTitle = formatNextRunTitle(
    followup.next_run_time,
    followup.user_timezone ?? followup.timezone,
  );

  const recurrenceLabel = followup.cron
    ? safeHumanizeCronExpression(followup.cron)
    : "Runs once";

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
      await deleteSchedule({ scheduleId: followup.id });
      toast({ title: "Follow-up deleted" });
      setIsDeleteOpen(false);
      invalidateAllScheduleQueries(queryClient);
    } catch (error) {
      toast({
        title: "Failed to delete follow-up",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    }
  }

  return {
    sessionHref,
    messagePreview,
    nextRunLabel,
    nextRunTitle: paused || !nextRunTitle ? undefined : nextRunTitle + onlyIf,
    recurrenceLabel,
    isDeleteOpen,
    openDelete,
    closeDelete,
    isDeleting,
    handleDelete,
    isViewOpen,
    openView,
    closeView,
    fullMessage: followup.message || "(no message)",
  };
}
