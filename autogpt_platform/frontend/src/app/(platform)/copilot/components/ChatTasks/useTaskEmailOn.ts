import { useChatTasks } from "./ChatTasksContext";

/** Whether a finished task's email can reach the person, as the chat's task
 *  list says. Unknown (still loading, or tasks off) counts as no, so the card
 *  never promises an email that may not come. */
export function useTaskEmailOn() {
  return useChatTasks()?.emailReachable ?? false;
}
