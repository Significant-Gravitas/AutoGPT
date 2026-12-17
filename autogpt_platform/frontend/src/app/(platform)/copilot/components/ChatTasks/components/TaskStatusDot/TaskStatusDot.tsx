import { cn } from "@/lib/utils";

/** What the mark says: the person is needed, a new result waits to be
 *  looked at, work is going on, or nothing calls for a look (muted beside
 *  a face, quiet beside a status word). */
export type TaskStatusTone =
  | "needs_you"
  | "new"
  | "working"
  | "muted"
  | "quiet";

// The one place a task's status takes a hue, and only as a small mark:
// never a fill behind text. Blue means something to look at; the action
// role means work going on.
const TONES: Record<TaskStatusTone, string> = {
  needs_you: "bg-warning",
  new: "bg-info",
  working: "bg-action",
  muted: "bg-fill-medium",
  quiet: "bg-fill-subtle",
};

const PLACES = {
  line: "size-1.5",
  face: "size-2 ring-2 ring-surface",
} as const;

interface Props {
  tone: TaskStatusTone;
  /** Beside words in a line, or on the corner of a face. */
  place: keyof typeof PLACES;
  /** The work is going on now: a working mark pulses. */
  live?: boolean;
  /** Layout only: where the mark sits. */
  className?: string;
}

/** A task's status as a dot, beside a grey word or on a face. It says
 *  nothing aloud: the word or the name beside it does. */
export function TaskStatusDot({ tone, place, live = false, className }: Props) {
  return (
    <span
      aria-hidden="true"
      data-testid="task-status-dot"
      data-tone={tone}
      className={cn(
        "inline-block shrink-0 rounded-full",
        PLACES[place],
        TONES[tone],
        tone === "working" && live && "motion-safe:animate-pulse",
        className,
      )}
    />
  );
}
