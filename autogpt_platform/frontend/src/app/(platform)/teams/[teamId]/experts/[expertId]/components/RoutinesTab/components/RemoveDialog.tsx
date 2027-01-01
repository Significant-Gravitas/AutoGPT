import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { useRemove } from "../useRemove";
import type { RoutineRequests } from "../useRoutineRequests";
import type { ShownRoutine } from "../useRoutinesTab";
import { ChangeLine } from "./ChangeLine";
import { Instructions } from "./Instructions";
import { Part } from "./Part";
import { RoutineLine, RoutineState } from "./RoutineLine";

interface Props {
  shown: ShownRoutine;
  expertName: string;
  requests: RoutineRequests;
  onClose: () => void;
  onRemoved: () => void;
}

export function RemoveDialog({
  shown,
  expertName,
  requests,
  onClose,
  onRemoved,
}: Props) {
  const { routine } = shown;
  const { isOther, isPromptOther, stops, remove } = useRemove({
    routine,
    requests,
    onRemoved,
  });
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
        {isOther ? (
          <div className="mb-4 flex flex-col gap-3">
            <ChangeLine
              line="It has changed since you opened this. Here is how it is now."
              stops={stops}
            />
            <div className="flex items-center gap-3 rounded-xl border border-border-base px-4 py-3">
              <RoutineLine shown={shown} />
              <RoutineState shown={shown} />
            </div>
            {isPromptOther ? (
              <Part title="What it does">
                <Instructions text={routine.prompt} />
              </Part>
            ) : null}
          </div>
        ) : null}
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
                if (await requests.switchOff(routine, true)) onClose();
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
            onClick={remove}
          >
            Remove
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
