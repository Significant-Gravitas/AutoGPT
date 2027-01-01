import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { InstallTeamWorkflowPicker } from "@/components/molecules/InstallWorkflowPicker/InstallTeamWorkflowPicker";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { describeWorkflowNeeds } from "../../needs";
import { useWorksWith } from "../../useWorksWith";
import { TabHeading } from "../TabHeading";
import { NotInstalled } from "./components/NotInstalled";
import { RemoveWorkflowDialog } from "./components/RemoveWorkflowDialog";
import { WorkflowRow } from "./components/WorkflowRow";

interface Props {
  expert: TeamExpert;
  teamName: string;
  canManage: boolean;
}

/** What the expert can run. */
export function WorkflowsTab({ expert, teamName, canManage }: Props) {
  const { name, workflows } = expert;
  const { offReason } = useOrgWork(expert.organization_id);
  const { needsOf } = useWorksWith(expert);
  const [isAdding, setIsAdding] = useState(false);
  const [removingID, setRemovingID] = useState<string | null>(null);
  // Gone once the expert is read again without it, which closes the question.
  const removing = workflows.find((workflow) => workflow.id === removingID);

  return (
    <section
      aria-label="Workflows"
      className="flex max-w-[46rem] flex-col gap-2"
    >
      <TabHeading
        title="Workflows"
        count={workflows.length}
        line={`What ${name} can run`}
        action={
          canManage ? (
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                variant="secondary"
                size="small"
                leadingIcon={PlusSignIcon}
                className="max-sm:min-w-0"
                disabled={offReason !== null}
                onClick={() => setIsAdding(true)}
              >
                <span className="max-sm:sr-only">Add a workflow</span>
              </Button>
            </ReadOnlyReasonTooltip>
          ) : null
        }
      />
      <NotInstalled
        expert={expert}
        canManage={canManage}
        offReason={offReason}
      />
      {workflows.length === 0 ? (
        <div className="flex flex-col gap-1 rounded-2xl bg-surface p-8 text-center smooth-shadow-ring-sm">
          <Text variant="body" tone="secondary">
            No workflows yet
          </Text>
          {canManage ? (
            <Text variant="small" tone="muted">
              Add one from the Marketplace or from {nameInSentence(teamName)}
              &apos;s own.
            </Text>
          ) : null}
        </div>
      ) : (
        <ul className="divide-y divide-separator overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm">
          {workflows.map((workflow) => (
            <WorkflowRow
              key={workflow.id}
              expert={expert}
              workflow={workflow}
              needs={describeWorkflowNeeds(needsOf(workflow))}
              onRemove={
                canManage ? () => setRemovingID(workflow.id) : undefined
              }
            />
          ))}
        </ul>
      )}
      {canManage ? (
        <InstallTeamWorkflowPicker
          expert={expert}
          teamName={teamName}
          isOpen={isAdding}
          onClose={() => setIsAdding(false)}
        />
      ) : null}
      {canManage && removing ? (
        <RemoveWorkflowDialog
          expert={expert}
          teamName={teamName}
          key={removing.id}
          workflow={removing}
          // An answer that comes late closes its own question only.
          onClose={() =>
            setRemovingID((id) => (id === removing.id ? null : id))
          }
        />
      ) : null}
    </section>
  );
}
