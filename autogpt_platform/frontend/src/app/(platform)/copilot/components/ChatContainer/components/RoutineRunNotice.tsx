import { Button } from "@/components/atoms/Button/Button";
import { Clock01Icon } from "@hugeicons/core-free-icons";
import { ReadOnlyNotice } from "./ReadOnlyNotice";

interface Props {
  isRunning: boolean;
  onStop: () => void;
}

export function RoutineRunNotice({ isRunning, onStop }: Props) {
  return (
    <ReadOnlyNotice
      icon={Clock01Icon}
      testID="routine-run-notice"
      action={
        isRunning ? (
          <Button variant="secondary" size="small" onClick={onStop}>
            Stop
          </Button>
        ) : null
      }
    >
      {isRunning
        ? "This run of a routine is still going. Nobody can write in it."
        : "This is a run of a routine, so nobody can write in it. To follow up, start a new chat with the expert."}
    </ReadOnlyNotice>
  );
}
