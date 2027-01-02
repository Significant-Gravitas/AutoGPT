import { Button } from "@/components/atoms/Button/Button";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { RoutineNotice } from "@/components/molecules/RoutineNotice/RoutineNotice";

import type { NewNotice } from "../useRoutineManaging";
import type { RoutineRequests } from "../useRoutineRequests";
import { Part } from "./Part";

interface Props {
  shown: NewNotice;
  requests: RoutineRequests;
  onClose: (shown: NewNotice) => void;
}

/** The server words what somebody takes on by what the routine does and may use.
 *  Where they chose otherwise, it can say so only once it is on. */
export function NewNoticeDialog({ shown, requests, onClose }: Props) {
  const { routine, notice } = shown;
  const close = () => onClose(shown);
  return (
    <Dialog
      title={`“${routine.title}” is on`}
      className="max-w-[34rem] min-w-0"
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) close();
        },
      }}
    >
      <Dialog.Content>
        <Part title="What you take on">
          <RoutineNotice notice={notice} />
        </Part>
        <Dialog.Footer>
          <Button
            variant="secondary"
            size="small"
            loading={requests.isPending(routine.id)}
            onClick={async () => {
              if (await requests.switchOff(routine, true)) close();
            }}
          >
            Switch it off
          </Button>
          <Button size="small" onClick={close}>
            Done
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
