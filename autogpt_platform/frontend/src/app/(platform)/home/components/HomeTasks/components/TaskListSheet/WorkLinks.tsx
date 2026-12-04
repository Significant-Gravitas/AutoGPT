import { Button } from "@/components/atoms/Button/Button";
import { finishedLabel, plural } from "../../helpers";

interface Props {
  finished: number;
  scheduled: number;
  onOpenFinished: () => void;
  onOpenScheduled: () => void;
}

/** Finished work and repeating tasks, each one click from Home:
 *  "6 tasks finished this week", "2 always-on tasks". */
export function WorkLinks({
  finished,
  scheduled,
  onOpenFinished,
  onOpenScheduled,
}: Props) {
  if (finished <= 0 && scheduled <= 0) return null;
  return (
    <div className="mt-2 flex flex-wrap justify-center gap-1">
      {finished > 0 ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          onClick={onOpenFinished}
        >
          {finishedLabel(finished)}
        </Button>
      ) : null}
      {scheduled > 0 ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          onClick={onOpenScheduled}
        >
          {plural(scheduled, "always-on task", "always-on tasks")}
        </Button>
      ) : null}
    </div>
  );
}
