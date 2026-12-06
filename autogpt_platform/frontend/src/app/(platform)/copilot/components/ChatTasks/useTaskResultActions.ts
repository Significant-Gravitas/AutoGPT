import {
  useAnswerNextStep,
  useMarkTaskSeen,
} from "@/app/api/__generated__/endpoints/tasks/tasks";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useContext, useRef, useState } from "react";
import { chatAnswerSurface } from "../../taskEmailLanding";
import { CopilotChatActionsContext } from "../CopilotChatActionsProvider/useCopilotChatActions";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useCopilotUIStore } from "../../store";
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
  // The composer's model choice, as a message sent now would carry it.
  const model = useCopilotUIStore((state) => state.copilotLlmModel);
  const [isRetrying, setIsRetrying] = useState(false);
  const retrying = useRef(false);
  // Trying again starts a turn on the server; only a chat that can follow
  // it (attach to its stream) offers it. The side panels cannot.
  const followTurn = chat?.onBackendTurn;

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

  // Picks the stuck task back up, as Home's "Try that step again" does: a
  // chat already working counts as on its way.
  async function retry(view: TaskView) {
    if (!followTurn || retrying.current) return;
    retrying.current = true;
    setIsRetrying(true);
    const outcome = await continueTask(view.session_id, model);
    retrying.current = false;
    setIsRetrying(false);
    const name = view.expert?.name || "Otto";
    if (outcome.kind !== "started" && outcome.kind !== "running") {
      toast({
        title: "Couldn't start again",
        description: continueText(outcome, name, "chat"),
        variant: "destructive",
      });
      return;
    }
    if (outcome.kind === "running")
      toast({ title: continueText(outcome, name, "chat") });
    followTurn();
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
    canRetry: Boolean(followTurn),
    isRetrying,
    isAnsweringNextStep: nextStep.isPending,
  };
}
