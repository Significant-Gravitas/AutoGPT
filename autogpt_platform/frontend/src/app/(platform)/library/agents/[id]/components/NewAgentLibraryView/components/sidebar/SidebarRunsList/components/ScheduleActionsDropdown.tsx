"use client";

import {
  getGetV1ListGraphExecutionsQueryKey,
  usePostV1ExecuteGraphAgent,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { useDeleteV1DeleteExecutionSchedule } from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { useToast } from "@/components/molecules/Toast/use-toast";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { invalidateAllScheduleQueries } from "@/services/schedules/invalidate-schedules";
import { useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { MoreVerticalIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { refetchSchedulesAfterDelete } from "../../../../helpers";

interface Props {
  agent: LibraryAgent;
  schedule: GraphExecutionJobInfo;
  canDelete: boolean;
  onDeleted?: () => void;
  onRunCreated?: (runID: string) => void;
}

export function ScheduleActionsDropdown({
  agent,
  schedule,
  canDelete,
  onDeleted,
  onRunCreated,
}: Props) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  const organizationId =
    schedule.organization_id ?? agent.organization_id ?? null;
  const teamId = schedule.team_id ?? agent.team_id ?? null;
  // Run now runs in the schedule's organization, so its plan decides.
  const { readOnlyReason } = useOrgPlanStatus(organizationId);
  const readOnlyReasonId = useId();

  const [isDeleting, setIsDeleting] = useState(false);
  const { mutateAsync: deleteSchedule } = useDeleteV1DeleteExecutionSchedule({
    request: getTenantRequestInit(organizationId, teamId),
  });

  const { mutateAsync: executeAgent, isPending: isRunning } =
    usePostV1ExecuteGraphAgent({
      request: getTenantRequestInit(organizationId, teamId),
    });

  async function handleDelete() {
    setIsDeleting(true);
    try {
      await deleteSchedule({ scheduleId: schedule.id });

      toast({ title: "Schedule deleted" });
      // The other lists; the workflow's own is read again before the
      // selection moves on.
      invalidateAllScheduleQueries(queryClient);
      await refetchSchedulesAfterDelete({
        queryClient,
        graphID: agent.graph_id,
        organizationId: agent.organization_id ?? null,
        teamId: agent.team_id ?? null,
        deletedScheduleID: schedule.id,
      });

      setShowDeleteDialog(false);
      onDeleted?.();
    } catch (error: unknown) {
      toast({
        title: "Failed to delete schedule",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    } finally {
      setIsDeleting(false);
    }
  }

  async function handleRunNow(e: React.MouseEvent) {
    e.stopPropagation();

    try {
      const res = await executeAgent({
        graphId: schedule.graph_id,
        graphVersion: schedule.graph_version,
        data: {
          inputs: schedule.input_data || {},
          credentials_inputs: schedule.input_credentials || {},
          source: "library",
        },
      });
      toast({ title: "Run started" });

      const newRunID = okData(res)?.id;

      await queryClient.invalidateQueries({
        queryKey: getTeamScopedQueryKey(
          getGetV1ListGraphExecutionsQueryKey(agent.graph_id),
          organizationId,
          teamId,
        ),
      });

      if (newRunID) {
        onRunCreated?.(newRunID);
      }
    } catch (error: unknown) {
      toast({
        title: "Failed to start run",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    }
  }

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button
            className="ml-auto shrink-0 rounded p-1 text-foreground-subtle hover:bg-surface-hover"
            onClick={(e) => e.stopPropagation()}
            aria-label="More actions"
          >
            <Icon icon={MoreVerticalIcon} className="h-5 w-5" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          {readOnlyReason ? (
            // Off, but kept in the menu's arrow-key order, unlike a disabled
            // item, so the reason is heard as well as seen.
            <DropdownMenuItem
              aria-disabled
              aria-describedby={readOnlyReasonId}
              onClick={(e) => e.stopPropagation()}
              onSelect={(e) => e.preventDefault()}
            >
              <div className="flex max-w-64 flex-col gap-0.5">
                <Text variant="body" tone="disabled">
                  Run now
                </Text>
                <Text id={readOnlyReasonId} variant="small" tone="muted">
                  {readOnlyReason}
                </Text>
              </div>
            </DropdownMenuItem>
          ) : (
            <DropdownMenuItem onClick={handleRunNow} disabled={isRunning}>
              {isRunning ? "Running..." : "Run now"}
            </DropdownMenuItem>
          )}
          {canDelete ? (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                onClick={(e) => {
                  e.stopPropagation();
                  setShowDeleteDialog(true);
                }}
              >
                Delete schedule
              </DropdownMenuItem>
            </>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>

      {canDelete ? (
        <Dialog
          controlled={{
            isOpen: showDeleteDialog,
            set: setShowDeleteDialog,
          }}
          styling={{ maxWidth: "32rem" }}
          title="Delete schedule"
        >
          <Dialog.Content>
            <div>
              <Text variant="large">
                Are you sure you want to delete this schedule? This action
                cannot be undone.
              </Text>
              <Dialog.Footer>
                <Button
                  variant="secondary"
                  disabled={isDeleting}
                  onClick={() => setShowDeleteDialog(false)}
                >
                  Cancel
                </Button>
                <Button
                  variant="destructive"
                  onClick={handleDelete}
                  loading={isDeleting}
                >
                  Delete Schedule
                </Button>
              </Dialog.Footer>
            </div>
          </Dialog.Content>
        </Dialog>
      ) : null}
    </>
  );
}
