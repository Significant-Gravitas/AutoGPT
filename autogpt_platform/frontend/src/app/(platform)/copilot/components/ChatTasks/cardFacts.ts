import { format } from "date-fns";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type {
  ExpertTaskResult,
  ExpertTaskStatus,
} from "../ExpertTaskCard/helpers";
import type { TodoItem } from "../TaskProgressBar/helpers";
import {
  currentLine,
  decisionOf,
  hasWaitingApproval,
  isClosedTask,
  nextStepOf,
  overlayLiveSteps,
  recordSteps,
  resultOf,
} from "./helpers";

/** What the card shows of a task, from its record and the latest turn's
 *  ticks. */
export function cardFacts(
  view: TaskView,
  status: ExpertTaskStatus,
  live: TodoItem[] | null,
) {
  return {
    steps: overlayLiveSteps(recordSteps(view.steps), live),
    line: currentLine(view, status, live),
    decided: decisionOf(view.result),
    result: resultOf(view),
    nextStep: nextStepOf(view),
    stuckReason: stuckReasonOf(view),
    nextRun: nextRunText(view.next_run_at),
    hasAsk: status === "needs_you" && hasWaitingApproval(view),
    unseenResult: status === "done" && !view.seen,
  };
}

/** A scheduled task's next run, as its card says it: the weekday, the date
 *  and the time, "Fri, Dec 18, 8:00 AM". A no-break space keeps "8:00 AM"
 *  on one line. Null when it is not known. */
function nextRunText(value: Date | string | null | undefined) {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  return format(date, "EEE, MMM d, h:mm\u00a0a");
}

/** The result without the files in `shown`, which the chat already shows
 *  right above the card; nothing when nothing else is left. */
export function withoutFiles(
  result: ExpertTaskResult | null,
  shown: string[],
): ExpertTaskResult | null {
  const all = result?.files ?? [];
  if (!result || !all.some((file) => shown.includes(file.id))) return result;
  const files = all.filter((file) => !shown.includes(file.id));
  if (!result.lead && !result.points?.length && files.length === 0) return null;
  return { ...result, files };
}

/** What went wrong, for a stuck task: the action that failed, else the
 *  step it stopped at. Never the title alone, which says nothing new. */
export function stuckReasonOf(view: TaskView): string | null {
  const failed = (view.approvals ?? []).find(
    (approval) => approval.state === "failed" && approval.headline,
  );
  if (failed) return `${failed.headline} didn't work.`;
  const steps = view.steps ?? [];
  const said = new Set([view.title, ...steps.map((item) => item.name)]);
  if (view.waiting_on && !said.has(view.waiting_on)) return view.waiting_on;
  const step =
    steps.find((item) => item.state === "failed") ??
    steps.find((item) => item.state === "doing");
  if (step) return `Stuck at: ${step.name}`;
  return view.standing && !said.has(view.standing) ? view.standing : null;
}

/** A stopped card can start tracking the chat again only while nothing in
 *  it is tracked already. */
export function canTrackAgain(tasks: TaskView[] | undefined) {
  return !(tasks ?? []).some((task) => !isClosedTask(task));
}
