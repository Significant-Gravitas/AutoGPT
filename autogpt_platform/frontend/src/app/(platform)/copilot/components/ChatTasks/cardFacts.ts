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
    result: resultOf(view.result),
    nextStep: nextStepOf(view),
    stuckReason: view.waiting_on || view.standing || null,
    nextRun: view.next_run_at
      ? formatWhen(new Date(view.next_run_at).toISOString())
      : null,
    hasAsk: status === "needs_you" && hasWaitingApproval(view),
    unseenResult: status === "done" && !view.seen,
  };
}

/** A stopped card can start tracking the chat again only while nothing in
 *  it is tracked already. */
export function canTrackAgain(tasks: TaskView[] | undefined) {
  return !(tasks ?? []).some((task) => !isClosedTask(task));
}
