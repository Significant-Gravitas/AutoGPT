import { useQueryClient } from "@tanstack/react-query";
import { isTaskQuery } from "./actionErrors";
import { refocusCard } from "./jumpTargets";

/** Once a task action lands: reads every task list again (this chat's,
 *  the other chat's and Home's), then, when the control that had focus
 *  went away with the old state, puts focus on the card that shows the
 *  new one. */
export function useSettleTasks() {
  const queryClient = useQueryClient();
  return function settle(focusTaskId: string | null) {
    const read = queryClient.invalidateQueries({ predicate: isTaskQuery });
    if (focusTaskId) void read.finally(() => refocusCard(focusTaskId));
  };
}
