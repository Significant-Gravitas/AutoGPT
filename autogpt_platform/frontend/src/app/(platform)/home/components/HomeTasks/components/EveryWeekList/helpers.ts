import { closeSentence } from "@/app/(platform)/copilot/components/ChatTasks/helpers";
import { firstName } from "../../helpers";
import type { HomeScheduledTaskView } from "../../types";

/** Who runs it and what it does: "Riley. Runs on its own.", then "Delivered
 *  3 weeks in a row." only from two weeks of delivered runs, never a count
 *  the record does not hold. */
export function weekLine(task: HomeScheduledTaskView) {
  const said = task.line.trim();
  const line = `${firstName(task.expert.name)}. ${said}${closeSentence(said)}`;
  const weeks = task.weeksInARow ?? 0;
  return weeks >= 2 ? `${line} Delivered ${weeks} weeks in a row.` : line;
}

/** "1 task runs on its own", "2 tasks run on their own". */
export function repeatsCount(count: number) {
  return count === 1
    ? "1 task runs on its own"
    : `${count} tasks run on their own`;
}
