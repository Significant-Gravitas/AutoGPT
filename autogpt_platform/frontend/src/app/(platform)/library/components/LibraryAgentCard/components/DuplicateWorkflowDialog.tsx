"use client";

import { Text } from "@/components/atoms/Text/Text";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import type { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  workflowName: string;
  selection: ReturnType<typeof useCreateTeamSelection>;
  isOpen: boolean;
  setIsOpen: (isOpen: boolean) => void;
  isDuplicating: boolean;
  onDuplicate: () => void;
}

/** In a company a copy can go to any of the person's teams, so it asks. */
export function DuplicateWorkflowDialog({
  workflowName,
  selection,
  isOpen,
  setIsOpen,
  isDuplicating,
  onDuplicate,
}: Props) {
  return (
    <Dialog
      title="Duplicate workflow"
      styling={{ maxWidth: "32rem" }}
      controlled={{ isOpen, set: setIsOpen }}
      onClose={selection.forgetCompanyWide}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-6">
          <Text variant="body" tone="secondary" className="break-words">
            Make a copy of “{workflowName}”.
          </Text>
          <TeamActionButton
            action="duplicate"
            selection={selection}
            onClick={onDuplicate}
            isBusy={isDuplicating}
            isDisabled={false}
            isInDialog
          />
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
