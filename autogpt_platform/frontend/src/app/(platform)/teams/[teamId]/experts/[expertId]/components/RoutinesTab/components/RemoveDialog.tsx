import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import type { RoutineRequests } from "../useRoutineRequests";

interface Props {
  routine: TeamExpertRoutine;
  expertName: string;
  requests: RoutineRequests;
  onClose: () => void;
  onRemoved: () => void;
}

export function RemoveDialog({
  routine,
  expertName,
  requests,
  onClose,
  onRemoved,
}: Props) {
  // One of the roster's is never installed again once somebody removed it.
  const isForGood = routine.from_roster;

  return (
    <Dialog
      title={`Remove “${routine.title}”?`}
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
        <div className="flex flex-col items-start gap-2">
          <Text variant="body" tone="secondary">
            {expertName} stops doing it.
          </Text>
          {isForGood ? (
            <Text variant="body" tone="secondary">
              It came with {expertName}. Once removed, it can&apos;t be brought
              back.
            </Text>
          ) : null}
          {isForGood && routine.enabled ? (
            <Button
              variant="link"
              size="inline"
              disabled={requests.isPending(routine.id)}
              onClick={async () => {
                if (await requests.switchOff(routine)) onClose();
              }}
            >
              Switch it off instead
            </Button>
          ) : null}
        </div>
        <Dialog.Footer>
          <Button variant="secondary" size="small" onClick={onClose}>
            Keep it
          </Button>
          <Button
            variant="destructive"
            size="small"
            loading={requests.isPending(routine.id)}
            onClick={async () => {
              if (await requests.remove(routine)) onRemoved();
            }}
          >
            Remove
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
