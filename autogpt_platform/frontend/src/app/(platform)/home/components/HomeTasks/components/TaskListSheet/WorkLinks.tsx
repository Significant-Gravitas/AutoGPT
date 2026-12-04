import { Button } from "@/components/atoms/Button/Button";
import { cn } from "@/lib/utils";
import { finishedLabel, plural } from "../../helpers";

interface Props {
  finished: number;
  scheduled: number;
  /** Each is handed the button pressed, so focus can go back to it. */
  onOpenFinished: (from: HTMLElement) => void;
  onOpenScheduled: (from: HTMLElement) => void;
  className?: string;
}

/** Finished work and repeating tasks, each one click from Home:
 *  "6 tasks finished this week", "2 always-on tasks". */
export function WorkLinks({
  finished,
  scheduled,
  onOpenFinished,
  onOpenScheduled,
  className,
}: Props) {
  if (finished <= 0 && scheduled <= 0) return null;
  return (
    <div className={cn("mt-2 flex flex-wrap justify-center gap-1", className)}>
      {finished > 0 ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          onClick={(event) => onOpenFinished(event.currentTarget)}
        >
          {finishedLabel(finished)}
        </Button>
      ) : null}
      {scheduled > 0 ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          onClick={(event) => onOpenScheduled(event.currentTarget)}
        >
          {plural(scheduled, "always-on task", "always-on tasks")}
        </Button>
      ) : null}
    </div>
  );
}
