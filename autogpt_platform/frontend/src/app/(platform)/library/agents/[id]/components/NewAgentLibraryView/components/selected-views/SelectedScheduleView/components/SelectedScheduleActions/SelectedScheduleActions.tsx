"use client";

import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { ReadOnlyReasonTooltip } from "../../../../ReadOnlyReasonTooltip";
import { AgentActionsDropdown } from "../../../AgentActionsDropdown";
import { SelectedActionsWrap } from "../../../SelectedActionsWrap";
import { EditScheduleModal } from "../EditScheduleModal/EditScheduleModal";
import { useSelectedScheduleActions } from "./useSelectedScheduleActions";
import { Delete02Icon, EyeIcon, PlayIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

type Props = {
  agent: LibraryAgent;
  scheduleId: string;
  schedule?: GraphExecutionJobInfo;
  canDelete: boolean;
  onDeleted?: (deletedScheduleID: string) => void;
  onSelectRun?: (id: string) => void;
};

export function SelectedScheduleActions({
  agent,
  scheduleId,
  schedule,
  canDelete,
  onDeleted,
  onSelectRun,
}: Props) {
  const {
    openInBuilderHref,
    showDeleteDialog,
    setShowDeleteDialog,
    handleDelete,
    isDeleting,
    handleRunNow,
    isRunning,
    runNowBlockedReason,
  } = useSelectedScheduleActions({
    agent,
    scheduleId,
    schedule,
    onDeleted,
    onSelectRun,
  });

  return (
    <>
      <SelectedActionsWrap>
        <ReadOnlyReasonTooltip reason={runNowBlockedReason ?? null}>
          <Button
            variant="icon"
            size="icon"
            aria-label="Run now"
            withTooltip={!runNowBlockedReason}
            onClick={handleRunNow}
            disabled={isRunning || !schedule || Boolean(runNowBlockedReason)}
          >
            {isRunning ? (
              <LoadingSpinner size="small" />
            ) : (
              <Icon icon={PlayIcon} size={18} />
            )}
          </Button>
        </ReadOnlyReasonTooltip>
        {openInBuilderHref && (
          <Button
            variant="icon"
            size="icon"
            as="NextLink"
            href={openInBuilderHref}
            target="_blank"
            aria-label="View scheduled task details"
          >
            <Icon icon={EyeIcon} size={18} />
          </Button>
        )}
        {schedule && canDelete && (
          <EditScheduleModal
            // A new schedule gets a new dialog, so no draft is saved to it.
            key={schedule.id}
            graphId={agent.graph_id}
            schedule={schedule}
            agent={agent}
            iconOnly
          />
        )}
        {canDelete ? (
          <Button
            variant="icon"
            size="icon"
            aria-label="Delete schedule"
            onClick={() => setShowDeleteDialog(true)}
            disabled={isDeleting}
          >
            {isDeleting ? (
              <LoadingSpinner size="small" />
            ) : (
              <Icon icon={Delete02Icon} size={18} />
            )}
          </Button>
        ) : null}
        <AgentActionsDropdown agent={agent} scheduleId={scheduleId} />
      </SelectedActionsWrap>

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
            <Text variant="large">
              Are you sure you want to delete this schedule? This action cannot
              be undone.
            </Text>
            <Dialog.Footer>
              <Button
                variant="secondary"
                onClick={() => setShowDeleteDialog(false)}
                disabled={isDeleting}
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
          </Dialog.Content>
        </Dialog>
      ) : null}
    </>
  );
}
