import { Clock01Icon } from "@hugeicons/core-free-icons";
import { ReadOnlyNotice } from "./ReadOnlyNotice";

export function RoutineRunNotice() {
  return (
    <ReadOnlyNotice icon={Clock01Icon} testID="routine-run-notice">
      This is a run of a routine, so nobody can write in it. To follow up, start
      a new chat with the expert.
    </ReadOnlyNotice>
  );
}
