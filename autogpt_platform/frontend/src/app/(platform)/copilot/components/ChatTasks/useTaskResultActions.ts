import {
  useAnswerNextStep,
  useMarkTaskSeen,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useContext } from "react";
import { CopilotChatActionsContext } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { toast } from "@/components/molecules/Toast/use-toast";
import { actionErrorText, attempt } from "./actionErrors";
import { continueTask, continueText } from "./continueTask";
import { useSettleTasks } from "./useSettleTasks";

/** What a person does with where a task ended: take up the next step it
 *  offers, let Home know its result was seen, or have the Expert try a
 *  stuck step again. */
export function useTaskResultActions() {
  const chat = useContext(CopilotChatActionsContext);
  const settle = useSettleTasks();
  const nextStep = useAnswerNextStep();
  const seen = useMarkTaskSeen();

  async function answerNextStep(view: TaskView, accept: boolean) {
    const answer = await attempt(
      () => nextStep.mutateAsync({ taskId: view.id, data: { accept } }),
      (error) => ({
        title: "Couldn't answer that",
        description: actionErrorText(error),
      }),
    );
    if (answer?.status === 200 && answer.data.turn_started)
      chat?.onBackendTurn?.();
    settle(view.id);
    return answer !== null;
  }

  // Picks the stuck task back up, as Home's "Try that step again" does: a
  // chat already working counts as on its way.
  async function retry(view: TaskView) {
    const name = view.expert?.name || "Otto";
    const outcome = await continueTask(view.session_id);
    if (outcome !== "started" && outcome !== "busy") {
      toast({
        title: "Couldn't start again",
        description: continueText(outcome, name, "chat"),
        variant: "destructive",
      });
      return;
    }
    if (outcome === "busy")
      toast({ title: continueText(outcome, name, "chat") });
    chat?.onBackendTurn?.();
    settle(view.id);
  }

  function markSeen(view: TaskView) {
    // Seen only keeps Home tidy; the card shows the result either way.
    seen.mutate({ taskId: view.id }, { onSuccess: () => settle(null) });
  }

  return {
    answerNextStep,
    markSeen,
    retry,
    isAnsweringNextStep: nextStep.isPending,
  };
}
