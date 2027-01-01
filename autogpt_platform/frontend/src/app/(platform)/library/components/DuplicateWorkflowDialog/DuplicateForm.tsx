"use client";

import { Text } from "@/components/atoms/Text/Text";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";

export interface DuplicateFormProps {
  workflowName: string;
  /** The team whose page it is on: a copy starts there. */
  startTeamId?: string;
  isDuplicating: boolean;
  /** `request` names the place the copy goes to. */
  onDuplicate: (request: RequestInit) => void;
}

/** Asks where a copy goes. Of its own, so that the team is worked out in an open
 *  dialog, not on every card, and a company-wide pick goes with it. */
export function DuplicateForm({
  workflowName,
  startTeamId,
  isDuplicating,
  onDuplicate,
}: DuplicateFormProps) {
  const selection = useCreateTeamSelection(undefined, undefined, startTeamId);
  return (
    <div className="flex flex-col gap-6">
      <Text variant="body" tone="secondary" className="break-words">
        Make a copy of “{workflowName}”.
      </Text>
      <TeamActionButton
        action="duplicate"
        selection={selection}
        onClick={() => onDuplicate(selection.teamRequestInit)}
        isBusy={isDuplicating}
        isDisabled={false}
        isInDialog
      />
    </div>
  );
}
