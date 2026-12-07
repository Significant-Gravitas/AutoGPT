"use client";

import { Calendar03Icon, PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { ExpertWorkflowRunButton } from "@/app/(platform)/team/[expertId]/components/ExpertWorkflowRunButton";
import { WorkflowCredentialStack } from "@/app/(platform)/team/[expertId]/components/WorkflowCredentialStack";
import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { safeHumanizeCronExpression } from "@/lib/cron-expression-utils";
import { StackSection } from "../../../../WorkspaceFileCards/components/StackSection";
import { PanelViewHeader } from "../../PanelStack/PanelViewHeader";
import type { RunRef } from "../../RunDetail/helpers";
import { ProfileRow } from "../ProfileRow";
import { useWorkflowDetail } from "./useWorkflowDetail";
import { WorkflowRunsSection } from "./WorkflowRunsSection";
import { WorkflowSteps } from "./WorkflowSteps";

interface Props {
  workflow: ExpertWorkflowRef;
  /** Null for Otto's workflows. */
  expertId: string | null;
  schedules: GraphExecutionJobInfo[];
  onBack: () => void;
  onOpenRun: (run: RunRef) => void;
}

/** One workflow: what it does, its steps, when it runs, what it needs, its
 *  latest runs, and the same Run and builder actions as its card. */
export function WorkflowDetailView({
  workflow,
  expertId,
  schedules,
  onBack,
  onOpenRun,
}: Props) {
  const detail = useWorkflowDetail({ workflow, expertId, schedules });
  const chain = workflow.chain ?? [];

  return (
    <div className="flex flex-col gap-4 pt-2">
      <PanelViewHeader title={detail.name} onBack={onBack} />

      {workflow.description && (
        <Text variant="body" tone="secondary" className="px-1">
          {workflow.description}
        </Text>
      )}

      <div className="flex flex-wrap items-center gap-2">
        {detail.libraryAgent && (
          <ExpertWorkflowRunButton
            agent={detail.libraryAgent}
            isTriggerWorkflow={detail.isTriggerWorkflow}
            onRunCreated={detail.openRun}
            onTriggerSetup={detail.openTriggers}
            variant="primary"
          />
        )}
        {detail.builderHref && (
          <Button
            as="NextLink"
            href={detail.builderHref}
            variant="outline"
            size="small"
            leadingIcon={PencilEdit02Icon}
          >
            Open in builder
          </Button>
        )}
      </div>

      <div className="mt-2 flex flex-col gap-6">
        {detail.cron && (
          <StackSection title="Schedule">
            <ProfileRow
              icon={Calendar03Icon}
              title={safeHumanizeCronExpression(detail.cron)}
              detail={detail.nextRun ? `Next run ${detail.nextRun}` : null}
            />
          </StackSection>
        )}

        {chain.length > 0 && (
          <StackSection title="Steps" count={chain.length} plain>
            <WorkflowSteps chain={chain} />
          </StackSection>
        )}

        {detail.credentialProviders.length > 0 && (
          <StackSection title="Integrations it needs" plain>
            <div className="flex min-w-0 items-center gap-3 px-1">
              <WorkflowCredentialStack providers={detail.credentialProviders} />
              <Text variant="body" tone="secondary" className="min-w-0">
                {detail.providerNames.join(", ")}
              </Text>
            </div>
          </StackSection>
        )}

        {detail.graphId && (
          <WorkflowRunsSection
            graphId={detail.graphId}
            libraryAgentId={workflow.library_agent_id}
            name={detail.name}
            onOpenRun={onOpenRun}
          />
        )}
      </div>
    </div>
  );
}
