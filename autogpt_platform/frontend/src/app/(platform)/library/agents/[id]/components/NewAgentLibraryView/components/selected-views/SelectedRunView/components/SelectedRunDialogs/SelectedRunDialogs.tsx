import type { GraphExecution } from "@/app/api/__generated__/models/graphExecution";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { RunAgentModal } from "../../../../modals/RunAgentModal/RunAgentModal";
import { CreateTemplateModal } from "../CreateTemplateModal/CreateTemplateModal";
import { RERUN_FORM_TITLE } from "../SelectedRunActions/helpers";
import type { useSelectedRunActions } from "../SelectedRunActions/useSelectedRunActions";
import { DeletedKeysNotice } from "../SelectedRunActions/components/DeletedKeysNotice";
import { RunVersionErrorDialog } from "../SelectedRunActions/components/RunVersionErrorDialog";

interface Props {
  organizationID: string | null;
  run: GraphExecution | undefined;
  actions: ReturnType<typeof useSelectedRunActions>;
  onSelectRun?: (id: string) => void;
  onScheduleCreated?: (schedule: GraphExecutionJobInfo) => void;
}

export function SelectedRunDialogs({
  organizationID,
  run,
  actions,
  onSelectRun,
  onScheduleCreated,
}: Props) {
  const {
    canRunManually,
    rerunForm,
    rerunAgent,
    hasRerunVersionError,
    isRetryingRerunVersion,
    retryRerunVersion,
    handleRerunFormOpenChange,
    handleCreateTemplate,
    isCreateTemplateModalOpen,
    setIsCreateTemplateModalOpen,
  } = actions;
  const { offReason } = useOrgWork(organizationID);

  if (!run) return null;

  return (
    <>
      {rerunForm && rerunAgent ? (
        <RunAgentModal
          agent={rerunAgent}
          title={RERUN_FORM_TITLE}
          controlled={{ isOpen: true, set: handleRerunFormOpenChange }}
          notice={<DeletedKeysNotice deletedKeys={rerunForm.deletedKeys} />}
          initialInputValues={rerunForm.inputs}
          initialInputCredentials={rerunForm.credentials}
          fieldsToPick={rerunForm.fieldsToPick}
          keepsSkippedCredentials
          onRunCreated={(execution) => onSelectRun?.(execution.id)}
          onScheduleCreated={onScheduleCreated}
        />
      ) : null}
      {rerunForm && hasRerunVersionError ? (
        <RunVersionErrorDialog
          version={run.graph_version}
          deletedKeys={rerunForm.deletedKeys}
          isRetrying={isRetryingRerunVersion}
          onRetry={retryRerunVersion}
          onOpenChange={handleRerunFormOpenChange}
        />
      ) : null}
      {canRunManually ? (
        // A form of its own for each task: what was typed for one doesn't
        // carry over to another
        <CreateTemplateModal
          key={run.id}
          isOpen={isCreateTemplateModalOpen}
          onClose={() => setIsCreateTemplateModalOpen(false)}
          onCreate={handleCreateTemplate}
          run={run}
          offReason={offReason}
        />
      ) : null}
    </>
  );
}
