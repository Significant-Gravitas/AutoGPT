import {
  useReassignTask,
  useStopTrackingTask,
  useTrackChat,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { toast } from "@/components/molecules/Toast/use-toast";
import { actionErrorText, attempt, reassignErrorText } from "./actionErrors";
import { useSettleTasks } from "./useSettleTasks";

/** Who has a task and whether it is tracked, changed from its card or
 *  pointer. Each says in plain words when it could not be done, and
 *  answers whether it went through. */
export function useTaskActions() {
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
    if (moved)
      toast({ title: `${name} has the task now.`, variant: "success" });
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

  async function trackChat(sessionId: string, fromTaskId: string) {
    const tracked = await attempt(
      () => track.mutateAsync({ data: { session_id: sessionId } }),
      (error) => ({
        title: "Couldn't track this chat",
        description: actionErrorText(error),
      }),
    );
    settle(tracked?.status === 200 ? tracked.data.id : fromTaskId);
    return tracked !== null;
  }

  return {
    reassignTask,
    stopTracking,
    trackChat,
    isTracking: track.isPending,
  };
}
