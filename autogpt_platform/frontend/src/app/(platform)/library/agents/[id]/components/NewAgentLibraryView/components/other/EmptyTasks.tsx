"use client";

import { getV1GetGraphVersion } from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV2ListLibraryAgentsQueryKey,
  useDeleteV2DeleteLibraryAgent,
} from "@/app/api/__generated__/endpoints/library/library";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { LibraryAgentPreset } from "@/app/api/__generated__/models/libraryAgentPreset";
import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { ShowMoreText } from "@/components/molecules/ShowMoreText/ShowMoreText";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { exportAsJSONFile } from "@/lib/utils";
import { formatDate } from "@/lib/utils/time";
import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { RunAgentModal } from "../modals/RunAgentModal/RunAgentModal";
import { RunDetailCard } from "../selected-views/RunDetailCard/RunDetailCard";
import { EmptyTasksIllustration } from "./EmptyTasksIllustration";
import { getBuilderHref } from "@/services/org-team/builder";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";

type Props = {
  agent: LibraryAgent;
  // Where no list of tasks stands beside it, which has the plan's line.
  hasPlanLine?: boolean;
  onRun?: (run: GraphExecutionMeta) => void;
  onTriggerSetup?: (preset: LibraryAgentPreset) => void;
  onScheduleCreated?: (schedule: GraphExecutionJobInfo) => void;
};

export function EmptyTasks({
  agent,
  hasPlanLine = false,
  onRun,
  onTriggerSetup,
  onScheduleCreated,
}: Props) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const router = useRouter();
  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  const [isDeletingAgent, setIsDeletingAgent] = useState(false);

  const { offReason } = useOrgWork(agent.organization_id ?? null);

  const scopeRequest = getTenantRequestInit(
    agent.organization_id,
    agent.team_id,
  );
  const { mutateAsync: deleteAgent } = useDeleteV2DeleteLibraryAgent({
    request: scopeRequest,
  });

  async function handleDeleteAgent() {
    if (!agent.id) return;

    setIsDeletingAgent(true);

    try {
      await deleteAgent({ libraryAgentId: agent.id });

      await queryClient.refetchQueries({
        queryKey: getTeamScopedQueryKey(
          getGetV2ListLibraryAgentsQueryKey(),
          agent.organization_id,
          agent.team_id,
        ),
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
        scopeRequest,
      );
      if (res.status === 200) {
        const filename = `${agent.name}_v${agent.graph_version}.json`;
        exportAsJSONFile(res.data, filename);
        toast({ title: "Workflow exported" });
      } else {
        toast({ title: "Failed to export workflow", variant: "destructive" });
      }
    } catch (error: unknown) {
      toast({
        title: "Failed to export workflow",
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
    }
  }
  const isPublished = Boolean(agent.marketplace_listing);
  const createdAt = formatDate(agent.created_at);
  const updatedAt = formatDate(agent.updated_at);
  const isUpdated = updatedAt !== createdAt;

  const setupButton = (
    <Button
      variant="primary"
      size="large"
      className="inline-flex w-full max-w-[19.75rem]"
      disabled={offReason !== null}
    >
      Setup your task
    </Button>
  );

  return (
    <div className="my-4 flex min-h-0 flex-1 flex-col gap-2 px-2 lg:flex-row">
      <RunDetailCard className="relative flex min-h-0 flex-1 flex-col overflow-hidden border-none">
        <div className="flex flex-1 flex-col items-center justify-center gap-0">
          <EmptyTasksIllustration className="-mt-20" />
          <div className="flex flex-col items-center gap-12">
            <div className="flex items-center justify-between gap-2">
              <div className="flex flex-col items-center gap-2">
                <Text variant="h4" as="h3" leading="inherit" align="center">
                  Ready to get started?
                </Text>
                <Text variant="large" className="text-center">
                  Run your workflow and this space will fill with your
                  workflow&apos;s activity
                </Text>
              </div>
            </div>
            <div className="flex flex-col items-center gap-3">
              {offReason ? (
                <ReadOnlyReasonTooltip reason={offReason}>
                  {setupButton}
                </ReadOnlyReasonTooltip>
              ) : null}
              {/* Kept while the button is off: what is typed in an open form stays. */}
              <RunAgentModal
                triggerSlot={offReason ? undefined : setupButton}
                agent={agent}
                onRunCreated={onRun}
                onTriggerSetup={onTriggerSetup}
                onScheduleCreated={onScheduleCreated}
              />
              {hasPlanLine ? (
                <PlanLine
                  organizationID={agent.organization_id ?? null}
                  className="max-w-sm"
                />
              ) : null}
            </div>
          </div>
        </div>
      </RunDetailCard>

      <div className="mt-4 flex flex-col gap-10 rounded-large border border-border-base p-6 lg:mt-0 lg:w-[29.5rem]">
        <Text variant="label" tone="muted">
          About this workflow
        </Text>
        <div className="flex flex-col gap-2">
          <Text variant="h4" className="[overflow-wrap:anywhere]">
            {agent.name}
          </Text>
          {isPublished ? (
            <Text variant="body">
              by {agent.marketplace_listing?.creator.name}
            </Text>
          ) : null}
        </div>
        <ShowMoreText
          previewLimit={170}
          variant="body"
          tone="body"
          className="-mt-4"
        >
          {agent.description ||
            `This workflow is not yet published. Once it is published, You can publish your workflow by clicking the "Publish" button in the workflow editor.`}
        </ShowMoreText>
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center gap-x-20 gap-y-4">
            <div className="flex flex-col gap-0">
              <Text variant="body" weight="medium">
                Workflow created on
              </Text>
              <Text variant="body" tone="body">
                {createdAt}
              </Text>
            </div>
            {isUpdated ? (
              <div className="flex flex-col gap-0">
                <Text variant="body" weight="medium">
                  Workflow updated on
                </Text>
                <Text variant="body" tone="body">
                  {updatedAt}
                </Text>
              </div>
            ) : null}
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-2 lg:flex-nowrap">
            <Button variant="secondary" size="small" asChild>
              <Link
                href={getBuilderHref({
                  graphId: agent.graph_id,

                  organizationId: agent.organization_id ?? null,
                  teamId: agent.team_id ?? null,
                })}
                target="_blank"
              >
                Edit workflow
              </Link>
            </Button>
            <Button variant="secondary" size="small" onClick={handleExport}>
              Export workflow to file
            </Button>
            {agent.can_delete !== false ? (
              <Button
                variant="secondary"
                size="small"
                onClick={() => setShowDeleteDialog(true)}
              >
                Delete workflow
              </Button>
            ) : null}
          </div>
        </div>
      </div>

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
    </div>
  );
}
