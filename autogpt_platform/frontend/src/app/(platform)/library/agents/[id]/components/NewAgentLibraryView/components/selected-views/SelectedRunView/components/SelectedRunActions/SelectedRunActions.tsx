import { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Button } from "@/components/atoms/Button/Button";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/components/PlanLine/ReadOnlyReasonTooltip";
import { AgentActionsDropdown } from "../../../AgentActionsDropdown";
import { SelectedActionsWrap } from "../../../SelectedActionsWrap";
import { ShareRunButton } from "../../../ShareRunButton/ShareRunButton";
import type { useSelectedRunActions } from "./useSelectedRunActions";
import {
  Album01Icon,
  CornerLeftUpIcon,
  CornerRightDownIcon,
  EyeIcon,
  StopIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

type Props = {
  agent: LibraryAgent;
  run: GraphExecution | undefined;
  // From the run's view, which renders the dialogs these buttons open
  actions: ReturnType<typeof useSelectedRunActions>;
  onClearSelectedRun?: () => void;
};

export function SelectedRunActions({
  agent,
  run,
  actions,
  onClearSelectedRun,
}: Props) {
  const {
    canRunManually,
    handleRunAgain,
    isOpeningRerunForm,
    handleStopRun,
    isRunningAgain,
    canStop,
    isStopping,
    openInBuilderHref,
    setIsCreateTemplateModalOpen,
  } = actions;

  const isRunning = run?.status === "RUNNING";
  const isRerunBusy = isRunningAgain || isOpeningRerunForm;
  // A rerun runs in the workflow's organization, so its plan decides.
  const { offReason } = useOrgWork(agent?.organization_id ?? null);

  if (!run || !agent) return null;

  return (
    <SelectedActionsWrap>
      {canRunManually && !isRunning ? (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="icon"
            size="icon"
            aria-label="Rerun task"
            withTooltip={!offReason}
            onClick={handleRunAgain}
            disabled={isRerunBusy || offReason !== null}
          >
            {isRerunBusy ? (
              <LoadingSpinner size="small" />
            ) : (
              <div className="relative flex flex-col items-center justify-center">
                <Icon
                  icon={CornerLeftUpIcon}
                  size={16}
                  className="relative bottom-[4px] z-base rotate-90"
                />
                <Icon
                  icon={CornerRightDownIcon}
                  size={16}
                  className="absolute bottom-[-5px] z-raised rotate-90"
                />
              </div>
            )}
          </Button>
        </ReadOnlyReasonTooltip>
      ) : null}
      {canStop ? (
        <Button
          variant="destructive"
          size="icon"
          aria-label="Stop task"
          onClick={handleStopRun}
          disabled={isStopping}
        >
          <Icon icon={StopIcon} size={18} />
        </Button>
      ) : null}
      {openInBuilderHref ? (
        <Button
          variant="icon"
          size="icon"
          as="NextLink"
          href={openInBuilderHref}
          target="_blank"
          aria-label="View task details"
        >
          <Icon icon={EyeIcon} size={18} />
        </Button>
      ) : null}
      <ShareRunButton
        graphId={agent.graph_id}
        executionId={run.id}
        isShared={run.is_shared}
        shareToken={run.share_token}
        organizationId={run.organization_id ?? agent.organization_id ?? null}
        teamId={run.team_id ?? agent.team_id ?? null}
      />
      {canRunManually && (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="icon"
            size="icon"
            aria-label="Save task as template"
            withTooltip={!offReason}
            onClick={() => setIsCreateTemplateModalOpen(true)}
            title={offReason ? undefined : "Create template"}
            disabled={offReason !== null}
          >
            <Icon icon={Album01Icon} size={18} />
          </Button>
        </ReadOnlyReasonTooltip>
      )}
      <AgentActionsDropdown
        agent={agent}
        run={run}
        agentGraphId={agent.graph_id}
        onClearSelectedRun={onClearSelectedRun}
      />
    </SelectedActionsWrap>
  );
}
