"use client";

import { Text } from "@/components/atoms/Text/Text";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface FormProps {
  workflowName: string;
  /** The team whose page it is on: a copy starts there. */
  startTeamId?: string;
  isDuplicating: boolean;
  /** `request` names the place the copy goes to. */
  onDuplicate: (request: RequestInit) => void;
}

interface Props extends FormProps {
  isOpen: boolean;
  setIsOpen: (isOpen: boolean) => void;
}

/** In a company a copy can go to any of the person's teams, so it asks. */
export function DuplicateWorkflowDialog({ isOpen, setIsOpen, ...form }: Props) {
  return (
    <Dialog
      title="Duplicate workflow"
      styling={{ maxWidth: "32rem" }}
      controlled={{ isOpen, set: setIsOpen }}
    >
      <Dialog.Content>
        <DuplicateForm {...form} />
      </Dialog.Content>
    </Dialog>
  );
}

// Of its own, so that the team is worked out in an open dialog, not on every
// card, and a company-wide pick goes with it.
export function DuplicateForm({
  workflowName,
  startTeamId,
  isDuplicating,
  onDuplicate,
}: FormProps) {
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
