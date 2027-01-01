"use client";

import { useDeleteV2DeleteAPreset } from "@/app/api/__generated__/endpoints/presets/presets";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { isWebhookPreset, refetchPresets } from "../../../../helpers";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { AgentActionsDropdown } from "../../AgentActionsDropdown";
import {
  Delete02Icon,
  FloppyDiskIcon,
  PlayIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  agent: LibraryAgent;
  templateId: string;
  onDeleted?: () => void;
  onSaveChanges?: () => void;
  onStartTask?: () => void;
  isSaving?: boolean;
  isStarting?: boolean;
  canStart: boolean;
  onSwitchToRunsTab?: () => void;
}

export function SelectedTemplateActions({
  agent,
  templateId,
  onDeleted,
  onSaveChanges,
  onStartTask,
  isSaving,
  isStarting,
  canStart,
  onSwitchToRunsTab,
}: Props) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [showDeleteDialog, setShowDeleteDialog] = useState(false);
  const organizationId = agent.organization_id ?? null;
  const teamId = agent.team_id ?? null;
  const { offReason } = useOrgWork(organizationId);

  const deleteMutation = useDeleteV2DeleteAPreset({
    request: getTenantRequestInit(organizationId, teamId),
    mutation: {
      onSuccess: async () => {
        toast({
          title: "Template deleted",
        });
        const presets = await refetchPresets({
          queryClient,
          graphID: agent.graph_id,
          organizationId,
          teamId,
        });

        setShowDeleteDialog(false);
        onDeleted?.();

        if (!presets.some((preset) => !isWebhookPreset(preset))) {
          onSwitchToRunsTab?.();
        }
      },
      onError: (error: any) => {
        toast({
          title: "Failed to delete template",
          description: error.message || "An unexpected error occurred.",
          variant: "destructive",
        });
      },
    },
  });

  function handleDelete() {
    deleteMutation.mutate({ presetId: templateId });
  }

  return (
    <>
      <div className="my-4 flex flex-col items-center gap-3">
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="icon"
            size="icon"
            aria-label="Save changes"
            withTooltip={!offReason}
            onClick={onSaveChanges}
            disabled={
              !onSaveChanges ||
              isSaving ||
              isStarting ||
              deleteMutation.isPending ||
              offReason !== null
            }
          >
            {isSaving ? (
              <LoadingSpinner size="small" />
            ) : (
              <Icon icon={FloppyDiskIcon} size={18} />
            )}
          </Button>
        </ReadOnlyReasonTooltip>
        {onStartTask && (
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              variant="icon"
              size="icon"
              aria-label="Start task from template"
              withTooltip={!offReason}
              onClick={onStartTask}
              disabled={
                !canStart ||
                isSaving ||
                isStarting ||
                deleteMutation.isPending ||
                offReason !== null
              }
            >
              {isStarting ? (
                <>
                  <LoadingSpinner size="small" />
                </>
              ) : (
                <>
                  <Icon icon={PlayIcon} size={16} />
                </>
              )}
            </Button>
          </ReadOnlyReasonTooltip>
        )}
        <Button
          variant="icon"
          size="icon"
          aria-label="Delete template"
          onClick={() => setShowDeleteDialog(true)}
          disabled={isSaving || isStarting || deleteMutation.isPending}
        >
          {deleteMutation.isPending ? (
            <LoadingSpinner size="small" />
          ) : (
            <Icon icon={Delete02Icon} size={18} />
          )}
        </Button>
        <AgentActionsDropdown agent={agent} />
      </div>

      <Dialog
        controlled={{
          isOpen: showDeleteDialog,
          set: setShowDeleteDialog,
        }}
        styling={{ maxWidth: "32rem" }}
        title="Delete template"
      >
        <Dialog.Content>
          <Text variant="large">
            Are you sure you want to delete this template? This action cannot be
            undone.
          </Text>
          <Dialog.Footer>
            <Button
              variant="secondary"
              onClick={() => setShowDeleteDialog(false)}
              disabled={deleteMutation.isPending}
            >
              Cancel
            </Button>
            <Button
              variant="destructive"
              onClick={handleDelete}
              loading={deleteMutation.isPending}
            >
              Delete
            </Button>
          </Dialog.Footer>
        </Dialog.Content>
      </Dialog>
    </>
  );
}
