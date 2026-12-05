import {
  useAnswerNextStep,
  useMarkTaskSeen,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useContext } from "react";
import { chatAnswerSurface } from "../../taskEmailLanding";
import { CopilotChatActionsContext } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { actionErrorText, attempt } from "./actionErrors";
import { useSettleTasks } from "./useSettleTasks";

/** What a person does with where a task ended: take up the next step it
 *  offers, let Home know its result was seen, or ask the Expert to try a
 *  stuck step again. */
export function useTaskResultActions() {
  const chat = useContext(CopilotChatActionsContext);
  const settle = useSettleTasks();
  const nextStep = useAnswerNextStep();
  const seen = useMarkTaskSeen();

  async function answerNextStep(view: TaskView, accept: boolean) {
    const answer = await attempt(
      () =>
        nextStep.mutateAsync({
          taskId: view.id,
          data: { accept, surface: chatAnswerSurface(view.session_id) },
        }),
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

  function markSeen(view: TaskView) {
    // Seen only keeps Home tidy; the card shows the result either way.
    seen.mutate({ taskId: view.id }, { onSuccess: () => settle(null) });
  }

  return {
    answerNextStep,
    markSeen,
    // Sends "Please try that again." to the Expert, as the person.
    retry: chat ? () => chat.onSend("Please try that again.") : undefined,
    isAnsweringNextStep: nextStep.isPending,
  };
}
