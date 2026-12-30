import { Button } from "@/components/atoms/Button/Button";
import { cn } from "@/lib/utils";
import { finishedLabel, plural } from "../../helpers";

interface Props {
  finished: number;
  scheduled: number;
  /** What `finished` counts over: this week, or the trial. */
  period?: "week" | "trial";
  /** Each is handed the button pressed, so focus can go back to it. */
  onOpenFinished: (from: HTMLElement) => void;
  onOpenScheduled: (from: HTMLElement) => void;
  className?: string;
}

/** Finished work and repeating tasks, each one click from Home:
 *  "6 tasks finished this week", "2 always-on tasks". The body grey, since
 *  below 580 px they are the only way into the receipt's lists, and the
 *  quieter one reads under AA at this size. */
export function WorkLinks({
  finished,
  scheduled,
  period,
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
          tone="body"
          onClick={(event) => onOpenFinished(event.currentTarget)}
        >
          {finishedLabel(finished, period)}
        </Button>
      ) : null}
      {scheduled > 0 ? (
        <Button
          variant="ghost"
          size="small"
          tone="body"
          onClick={(event) => onOpenScheduled(event.currentTarget)}
        >
          {plural(scheduled, "always-on task", "always-on tasks")}
        </Button>
      ) : null}
    </div>
  );
}
