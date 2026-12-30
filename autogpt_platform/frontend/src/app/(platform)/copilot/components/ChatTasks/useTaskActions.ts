import {
  useReassignTask,
  useStopTrackingTask,
  useTrackChat,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { SESSION_LIST_QUERY_KEY } from "../../useSessionList";
import { actionErrorText, attempt, reassignErrorText } from "./actionErrors";
import { useSettleTasks } from "./useSettleTasks";

/** Who has a task and whether it is tracked, changed from its card or
 *  pointer. Each says in plain words when it could not be done, and
 *  answers whether it went through. */
export function useTaskActions() {
  const queryClient = useQueryClient();
  const settle = useSettleTasks();
  const reassign = useReassignTask();
  const stop = useStopTrackingTask();
  const track = useTrackChat();

  async function reassignTask(view: TaskView, expertId: string, name: string) {
    const moved = await attempt(
      () =>
        reassign.mutateAsync({
          taskId: view.id,
          data: { expert_id: expertId },
        }),
      (error) => ({
        title: `Couldn't give it to ${name}`,
        description: reassignErrorText(error, view),
      }),
    );
    if (moved) {
      toast({ title: `${name} has the task now.`, variant: "success" });
      readChatsAgain();
    }
    // The new owner's pointer takes the card's place.
    settle(moved?.status === 200 ? moved.data.id : view.id);
    return moved !== null;
  }

  async function stopTracking(view: TaskView) {
    const stopped = await attempt(
      () => stop.mutateAsync({ taskId: view.id }),
      (error) => ({
        title: "Couldn't stop tracking this task",
        description: actionErrorText(error),
      }),
    );
    settle(view.id);
    return stopped !== null;
  }

  /** Tracks `sessionId` again. From the chat that handed it out
   *  (`fromSessionId`), the task shows there as a pointer once more. */
  async function trackChat(
    sessionId: string,
    fromTaskId: string,
    from?: { fromSessionId: string; ownerName: string },
  ) {
    const tracked = await attempt(
      () =>
        track.mutateAsync({
          data: {
            session_id: sessionId,
            ...(from ? { from_session_id: from.fromSessionId } : {}),
          },
        }),
      (error) => ({
        title: "Couldn't track this chat",
        description: actionErrorText(error),
      }),
    );
    const view = tracked?.status === 200 ? tracked.data : null;
    if (tracked) readChatsAgain();
    // Their chat has a task of its own already: it stays tracked there, and
    // nothing here changes, so focus stays where it is.
    if (view && from && view.from_session_id !== from.fromSessionId) {
      toast({
        title: `${from.ownerName}'s chat is tracked already`,
        description: "Open their chat to see the task.",
      });
      settle(null);
      return true;
    }
    settle(view?.id ?? fromTaskId);
    return tracked !== null;
  }

  /** The sidebar reads its chats again, so it lists the chat that holds the
   *  task now. Its grouped reads live under the same key. */
  function readChatsAgain() {
    void queryClient.invalidateQueries({ queryKey: SESSION_LIST_QUERY_KEY });
  }

  return {
    reassignTask,
    stopTracking,
    trackChat,
    isTracking: track.isPending,
  };
}
