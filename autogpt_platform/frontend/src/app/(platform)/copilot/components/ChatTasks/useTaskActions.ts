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
  const refetch = () => tasks?.refetch();

  async function reassignTask(view: TaskView, expertId: string, name: string) {
    try {
      await reassign.mutateAsync({
        taskId: view.id,
        data: { expert_id: expertId },
      });
      toast({ title: `${name} has the task now.`, variant: "success" });
    } catch (error) {
      toast({
        title: `Couldn't give it to ${name}`,
        description: reassignErrorText(error, view),
        variant: "destructive",
      });
    } finally {
      refetch();
    }
  }

  async function stopTracking(view: TaskView) {
    try {
      await stop.mutateAsync({ taskId: view.id });
    } catch (error) {
      toast({
        title: "Couldn't stop tracking this task",
        description: actionErrorText(error),
        variant: "destructive",
      });
    } finally {
      refetch();
    }
  }

  async function trackChat() {
    if (!tasks) return;
    try {
      await track.mutateAsync({ data: { session_id: tasks.sessionId } });
    } catch (error) {
      toast({
        title: "Couldn't track this chat",
        description: actionErrorText(error),
        variant: "destructive",
      });
    } finally {
      refetch();
    }
  }

  async function answerNextStep(view: TaskView, accept: boolean) {
    try {
      const response = await nextStep.mutateAsync({
        taskId: view.id,
        data: { accept },
      });
      if (response.status === 200 && response.data.turn_started)
        chat?.onBackendTurn?.();
    } catch (error) {
      toast({
        title: "Couldn't answer that",
        description: actionErrorText(error),
        variant: "destructive",
      });
    } finally {
      refetch();
    }
  }

  async function markSeen(view: TaskView) {
    try {
      await seen.mutateAsync({ taskId: view.id });
      refetch();
    } catch {
      // Seen only keeps Home tidy; the card shows the result either way.
    }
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
    isStopping: stop.isPending,
    isAnsweringNextStep: nextStep.isPending,
  };
}
