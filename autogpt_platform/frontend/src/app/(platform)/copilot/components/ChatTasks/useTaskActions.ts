import {
  useAnswerNextStep,
  useMarkTaskSeen,
  useReassignTask,
  useStopTrackingTask,
  useTrackChat,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useContext } from "react";
import { CopilotChatActionsContext } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { useChatTasks } from "./ChatTasksContext";
import { actionErrorText, reassignErrorText } from "./actionErrors";

/** What a person does to a task from its card or pointer. Each one reads
 *  the chat's tasks again once it lands, and says in plain words when it
 *  could not be done. */
export function useTaskActions() {
  const tasks = useChatTasks();
  const chat = useContext(CopilotChatActionsContext);
  const reassign = useReassignTask();
  const stop = useStopTrackingTask();
  const track = useTrackChat();
  const nextStep = useAnswerNextStep();
  const seen = useMarkTaskSeen();

  /** Runs `action`, says so when it fails, then reads the tasks again. */
  async function act(
    action: () => Promise<unknown>,
    failure: (error: unknown) => { title: string; description: string },
  ) {
    try {
      await action();
    } catch (error) {
      toast({ ...failure(error), variant: "destructive" });
    }
    tasks?.refetch();
  }

  function reassignTask(view: TaskView, expertId: string, name: string) {
    return act(
      async () => {
        await reassign.mutateAsync({
          taskId: view.id,
          data: { expert_id: expertId },
        });
        toast({ title: `${name} has the task now.`, variant: "success" });
      },
      (error) => ({
        title: `Couldn't give it to ${name}`,
        description: reassignErrorText(error, view),
      }),
    );
  }

  function stopTracking(view: TaskView) {
    return act(
      () => stop.mutateAsync({ taskId: view.id }),
      (error) => ({
        title: "Couldn't stop tracking this task",
        description: actionErrorText(error),
      }),
    );
  }

  function trackChat() {
    if (!tasks) return;
    return act(
      () => track.mutateAsync({ data: { session_id: tasks.sessionId } }),
      (error) => ({
        title: "Couldn't track this chat",
        description: actionErrorText(error),
      }),
    );
  }

  function answerNextStep(view: TaskView, accept: boolean) {
    return act(
      async () => {
        const response = await nextStep.mutateAsync({
          taskId: view.id,
          data: { accept },
        });
        if (response.status === 200 && response.data.turn_started)
          chat?.onBackendTurn?.();
      },
      (error) => ({
        title: "Couldn't answer that",
        description: actionErrorText(error),
      }),
    );
  }

  function markSeen(view: TaskView) {
    // Seen only keeps Home tidy; the card shows the result either way.
    seen.mutate({ taskId: view.id }, { onSuccess: () => tasks?.refetch() });
  }

  function retry() {
    chat?.onSend("Please try that again.");
  }

  return {
    reassignTask,
    stopTracking,
    trackChat,
    answerNextStep,
    markSeen,
    retry: chat ? retry : undefined,
    isTracking: track.isPending,
    isAnsweringNextStep: nextStep.isPending,
  };
}
