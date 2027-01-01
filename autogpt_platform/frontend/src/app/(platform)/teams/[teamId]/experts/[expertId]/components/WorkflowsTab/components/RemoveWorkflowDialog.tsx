import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  nameInSentence,
  startSentence,
} from "@/components/molecules/TeamRow/helpers";

import { getWorkflowName } from "../helpers";
import { useRemoveWorkflow } from "../useRemoveWorkflow";

interface Props {
  expert: TeamExpert;
  teamName: string;
  workflow: ExpertWorkflowRef;
  onClose: () => void;
}

export function RemoveWorkflowDialog({
  expert,
  teamName,
  workflow,
  onClose,
}: Props) {
  const { remove, isRemoving } = useRemoveWorkflow({
    expert,
    workflow,
    onClose,
  });

  return (
    <Dialog
      title={`Remove “${getWorkflowName(workflow)}” from ${expert.name}?`}
      variant="compact"
      className="max-w-[30rem] min-w-0"
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <Text variant="body" tone="secondary">
          {expert.name} can no longer run it.{" "}
          {startSentence(nameInSentence(teamName))} keeps it.
        </Text>
        <Dialog.Footer>
          <Button variant="secondary" size="small" onClick={onClose}>
            Keep it
          </Button>
          <Button
            variant="destructive"
            size="small"
            loading={isRemoving}
            onClick={remove}
          >
            Remove
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
