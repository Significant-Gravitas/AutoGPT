import { useGetV2GetAnsweredReviewsWaitingToRunForChatSession } from "@/app/api/__generated__/endpoints/executions/executions";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { okData } from "@/app/api/helpers";
import { usePendingReviewsForChatSession } from "@/hooks/usePendingReviews";
import { useContext } from "react";
import { isGateReview, toApprovalItem } from "../../../ApprovalQueue/helpers";
import { CopilotChatActionsContext } from "../../../CopilotChatActionsProvider/useCopilotChatActions";
import {
  approvalKey,
  isOnTaskCard,
  useChatTasks,
} from "../../ChatTasksContext";

/** The approval cards this task waits on, read from the chat's own queue
 *  (the same request the queue makes), answered the way the queue answers
 *  them. */
export function useTaskAskSlot(view: TaskView) {
  const tasks = useChatTasks();
  const chat = useContext(CopilotChatActionsContext);
  const own = new Set(
    (view.approvals ?? [])
      .filter((approval) => approval.waiting)
      .map((approval) =>
        approvalKey(approval.review_id, approval.tool_call_id),
      ),
  );
  const pending = usePendingReviewsForChatSession(view.session_id);
  const { data: answered } =
    useGetV2GetAnsweredReviewsWaitingToRunForChatSession(view.session_id, {
      query: { select: okData, gcTime: 0, refetchOnWindowFocus: false },
    });

  const reviews = pending.pendingReviews
    .filter((review) => isGateReview(review) && isOnTaskCard(own, review))
    .sort((a, b) => +new Date(a.created_at) - +new Date(b.created_at));

  async function handleAnswered(turnFollows: boolean) {
    await pending.refetch();
    tasks?.refetch();
    if (turnFollows) chat?.onBackendTurn?.();
  }

  return {
    items: reviews.map(toApprovalItem),
    reviews,
    answered: (answered ?? []).filter((review) => isOnTaskCard(own, review)),
    isLoading: pending.isLoading,
    isError: Boolean(pending.error),
    retry: () => pending.refetch(),
    expert: view.expert
      ? {
          id: view.expert.id,
          name: view.expert.name,
          role: view.expert.role,
          avatar_url: view.expert.avatar_url ?? null,
        }
      : null,
    onAnswered: handleAnswered,
    onContinued: () => chat?.onBackendTurn?.(),
  };
}
