import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { ExpertTaskStatus } from "../ExpertTaskCard/helpers";
import type { TodoItem } from "../TaskProgressBar/helpers";
import { formatWhen } from "../ToolChain/resultHelpers";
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
    result: resultOf(view.result, Boolean(view.plain_result)),
    nextStep: nextStepOf(view),
    stuckReason: stuckReasonOf(view),
    nextRun: view.next_run_at
      ? formatWhen(new Date(view.next_run_at).toISOString())
      : null,
    hasAsk: status === "needs_you" && hasWaitingApproval(view),
    unseenResult: status === "done" && !view.seen,
  };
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
