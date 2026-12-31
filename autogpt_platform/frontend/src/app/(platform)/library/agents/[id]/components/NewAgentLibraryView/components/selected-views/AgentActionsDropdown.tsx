"use client";

import {
  getGetV1ListGraphExecutionsQueryKey,
  getV1GetGraphVersion,
  useDeleteV1DeleteGraphExecution,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV2ListLibraryAgentsQueryKey,
  useDeleteV2DeleteLibraryAgent,
} from "@/app/api/__generated__/endpoints/library/library";
import {
  getGetV1ListExecutionSchedulesForAGraphQueryOptions,
  useDeleteV1DeleteExecutionSchedule,
} from "@/app/api/__generated__/endpoints/schedules/schedules";
import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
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
import { useIsKeptByAdmins } from "@/components/contextual/TeamPicker/useIsKeptByAdmins";
import { exportAsJSONFile } from "@/lib/utils";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

import { ShareAgentDialog } from "@/app/(platform)/library/components/ShareAgentDialog/ShareAgentDialog";
import { canShareWithATeam } from "@/app/(platform)/library/components/ShareAgentDialog/helpers";
import { getBuilderHref } from "@/services/org-team/builder";

interface Props {
  agent: LibraryAgent;
  scheduleId?: string;
  run?: GraphExecution;
  agentGraphId?: string;
  onClearSelectedRun?: () => void;
}

export function AgentActionsDropdown({
  agent,
  run,
  agentGraphId,
  scheduleId,
  onClearSelectedRun,
}: Props) {
  const { toast } = useToast();
  const organizationId = agent.organization_id ?? null;
  const teamId = agent.team_id ?? null;

  const { mutateAsync: deleteAgent } = useDeleteV2DeleteLibraryAgent({
    request: getTenantRequestInit(organizationId, teamId),
  });

  const { mutateAsync: deleteRun, isPending: isDeletingRun } =
    useDeleteV1DeleteGraphExecution({
      request: getTenantRequestInit(organizationId, teamId),
    });

  const queryClient = useQueryClient();
  const router = useRouter();
  const [isDeletingAgent, setIsDeletingAgent] = useState(false);
  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  const [showDeleteRunDialog, setShowDeleteRunDialog] = useState(false);
  const [showShareDialog, setShowShareDialog] = useState(false);

  // Share only makes sense in a team organization; the backend enforces
  // owner/admin rights and the dialog's toast shows a refusal.
  const isKeptByAdmins = useIsKeptByAdmins(agent);
  const canShare = useOrgTeamStore(canShareWithATeam);
  const showOrgSettings = useGetFlag(Flag.SHOW_ORG_SETTINGS);

  const { mutateAsync: deleteSchedule } = useDeleteV1DeleteExecutionSchedule({
    request: getTenantRequestInit(organizationId, teamId),
  });
  const [isDeletingSchedule, setIsDeletingSchedule] = useState(false);
  const [showDeleteScheduleDialog, setShowDeleteScheduleDialog] =
    useState(false);

  async function handleDeleteAgent() {
    if (!agent.id) return;

    setIsDeletingAgent(true);

    try {
      await deleteAgent({ libraryAgentId: agent.id });

      await queryClient.refetchQueries({
        queryKey: getGetV2ListLibraryAgentsQueryKey(),
      });

      toast({ title: "Workflow deleted" });
      setShowDeleteDialog(false);
      router.push("/library");
    } catch (error: unknown) {
      toast({
        title: "Failed to delete workflow",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    } finally {
      setIsDeletingAgent(false);
    }
  }

  async function handleExport() {
    try {
      const res = await getV1GetGraphVersion(
        agent.graph_id,
        agent.graph_version,
        { for_export: true },
        getTenantRequestInit(organizationId, teamId),
      );
      if (res.status === 200) {
        const filename = `${agent.name}_v${agent.graph_version}.json`;
        exportAsJSONFile(res.data as any, filename);
        toast({ title: "Workflow exported" });
      } else {
        toast({ title: "Failed to export workflow", variant: "destructive" });
      }
    } catch (e: any) {
      toast({
        title: "Failed to export workflow",
        description: e?.message,
        variant: "destructive",
      });
    }
  }

  async function handleDeleteRun() {
    if (!run?.id || !agentGraphId) return;

    try {
      await deleteRun({ graphExecId: run.id });

      toast({ title: "Task deleted" });

      await queryClient.refetchQueries({
        queryKey: getTeamScopedQueryKey(
          getGetV1ListGraphExecutionsQueryKey(agentGraphId),
          organizationId,
          teamId,
        ),
      });

      if (onClearSelectedRun) onClearSelectedRun();

      setShowDeleteRunDialog(false);
    } catch (error: unknown) {
      toast({
        title: "Failed to delete task",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
    }
  }

  async function handleDeleteSchedule() {
    setIsDeletingSchedule(true);
    try {
      await deleteSchedule({ scheduleId: scheduleId ?? "" });
      toast({ title: "Schedule deleted" });

      await queryClient.invalidateQueries({
        queryKey: getTeamScopedQueryKey(
          getGetV1ListExecutionSchedulesForAGraphQueryOptions(
            agentGraphId ?? "",
          ).queryKey,
          organizationId,
          teamId,
        ),
      });

      setShowDeleteDialog(false);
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
      setIsDeletingSchedule(false);
    }
  }

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            variant="icon"
            size="icon"
            aria-label="More actions"
            className="min-w-fit"
          >
            <Icon icon={MoreHorizontalIcon} size={18} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          {run ? (
            <>
              <DropdownMenuItem onClick={() => setShowDeleteRunDialog(true)}>
                Delete this task
              </DropdownMenuItem>
              <DropdownMenuSeparator />
            </>
          ) : null}
          <DropdownMenuItem asChild>
            <Link
              href={getBuilderHref({
                graphId: agent.graph_id,

                organizationId: agent.organization_id ?? null,
                teamId: agent.team_id ?? null,
              })}
              target="_blank"
              className="flex items-center gap-2"
            >
              {isKeptByAdmins ? "Look inside" : "Edit workflow"}
            </Link>
          </DropdownMenuItem>
          <DropdownMenuItem onClick={handleExport}>
            Export workflow to file
          </DropdownMenuItem>
          {showOrgSettings && canShare && !isKeptByAdmins ? (
            <DropdownMenuItem
              onClick={() => setShowShareDialog(true)}
              data-testid="agent-actions-share"
            >
              Share with a team
            </DropdownMenuItem>
          ) : null}
          {agent.can_delete !== false ? (
            <DropdownMenuItem onClick={() => setShowDeleteDialog(true)}>
              Delete workflow
            </DropdownMenuItem>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>

      <Dialog
        controlled={{
          isOpen: showDeleteRunDialog,
          set: setShowDeleteRunDialog,
        }}
        styling={{ maxWidth: "32rem" }}
        title="Delete task"
      >
        <Dialog.Content>
          <div>
            <Text variant="large">
              Are you sure you want to delete this task? This action cannot be
              undone.
            </Text>
            <Dialog.Footer>
              <Button
                variant="secondary"
                disabled={isDeletingRun}
                onClick={() => setShowDeleteRunDialog(false)}
              >
                Cancel
              </Button>
              <Button
                variant="destructive"
                onClick={handleDeleteRun}
                loading={isDeletingRun}
              >
                Delete Task
              </Button>
            </Dialog.Footer>
          </div>
        </Dialog.Content>
      </Dialog>

      <Dialog
        controlled={{
          isOpen: showDeleteDialog,
          set: setShowDeleteDialog,
        }}
        styling={{ maxWidth: "32rem" }}
        title="Delete workflow"
      >
        <Dialog.Content>
          <div>
            <Text variant="large">
              Are you sure you want to delete this workflow? This action cannot
              be undone.
            </Text>
            <Dialog.Footer>
              <Button
                variant="secondary"
                disabled={isDeletingAgent}
                onClick={() => setShowDeleteDialog(false)}
              >
                Cancel
              </Button>
              <Button
                variant="destructive"
                onClick={handleDeleteAgent}
                loading={isDeletingAgent}
              >
                Delete Workflow
              </Button>
            </Dialog.Footer>
          </div>
        </Dialog.Content>
      </Dialog>

      <Dialog
        controlled={{
          isOpen: showDeleteScheduleDialog,
          set: setShowDeleteScheduleDialog,
        }}
        styling={{ maxWidth: "32rem" }}
        title="Delete schedule"
      >
        <Dialog.Content>
          <div>
            <Text variant="large">
              Are you sure you want to delete this schedule? This action cannot
              be undone.
            </Text>
            <Dialog.Footer>
              <Button
                variant="secondary"
                disabled={isDeletingSchedule}
                onClick={() => setShowDeleteScheduleDialog(false)}
              >
                Cancel
              </Button>
              <Button
                variant="destructive"
                onClick={handleDeleteSchedule}
                loading={isDeletingSchedule}
              >
                Delete Schedule
              </Button>
            </Dialog.Footer>
          </div>
        </Dialog.Content>
      </Dialog>

      {canShare ? (
        <ShareAgentDialog
          agent={agent}
          isOpen={showShareDialog}
          setIsOpen={setShowShareDialog}
        />
      ) : null}
    </>
  );
}
