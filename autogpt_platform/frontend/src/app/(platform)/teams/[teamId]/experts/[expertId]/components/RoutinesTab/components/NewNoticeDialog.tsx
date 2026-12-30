import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { Button } from "@/components/atoms/Button/Button";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { RoutineNotice } from "@/components/molecules/RoutineNotice/RoutineNotice";

import type { RoutineRequests } from "../useRoutineRequests";
import { Part } from "./Part";

interface Props {
  routine: TeamExpertRoutine;
  notice: string;
  requests: RoutineRequests;
  onClose: () => void;
}

/** The server words what somebody takes on by what the routine does and may use.
 *  Where they chose otherwise, it can say so only once it is on. */
export function NewNoticeDialog({ routine, notice, requests, onClose }: Props) {
  return (
    <Dialog
      title={`“${routine.title}” is on`}
      className="max-w-[34rem] min-w-0"
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) onClose();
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
            loading={requests.isPending}
            onClick={async () => {
              if (await requests.switchOff(routine)) onClose();
            }}
          >
            Switch it off
          </Button>
          <Button size="small" onClick={onClose}>
            Done
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
