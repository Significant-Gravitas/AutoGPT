import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionQueryKey,
  useGetV2GetAnsweredReviewsWaitingToRunForChatSession,
} from "@/app/api/__generated__/endpoints/executions/executions";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { usePendingReviewsForChatSession } from "@/hooks/usePendingReviews";
import { useContext } from "react";
import { isGateReview, toApprovalItem } from "../../../ApprovalQueue/helpers";
import { CopilotChatActionsContext } from "../../../CopilotChatActionsProvider/useCopilotChatActions";
import { useCopilotTenantScope } from "../../../../CopilotTenantScopeContext";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import {
  approvalKey,
  isOnTaskCard,
  useChatTasks,
} from "../../ChatTasksContext";

/** The approval cards this task waits on, read from the chat's own queue
 *  (the same request the queue makes, in the chat's organization and team),
 *  answered the way the queue answers them. */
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
  const { organizationId, teamId } = useCopilotTenantScope();
  const pending = usePendingReviewsForChatSession(
    view.session_id,
    organizationId,
    teamId,
  );
  const { data: answered } =
    useGetV2GetAnsweredReviewsWaitingToRunForChatSession(view.session_id, {
      query: {
        queryKey: getTeamScopedQueryKey(
          getGetV2GetAnsweredReviewsWaitingToRunForChatSessionQueryKey(
            view.session_id,
          ),
          organizationId,
          teamId,
        ),
        select: okData,
        gcTime: 0,
        refetchOnWindowFocus: false,
      },
      request: getTenantRequestInit(organizationId, teamId),
    });

  const reviews = pending.pendingReviews
    .filter((review) => isGateReview(review) && isOnTaskCard(own, review))
    .sort((a, b) => +new Date(a.created_at) - +new Date(b.created_at));

  async function handleAnswered(turnFollows: boolean) {
    await pending.refetch();
    tasks?.refetch();
    if (turnFollows) chat?.onBackendTurn?.();
  }

  const waiting = (view.approvals ?? []).filter((approval) => approval.waiting);
  return {
    name: view.expert?.name || AUTOPILOT_NAME,
    askLine: askLine(view, waiting),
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

/** One approval asks its own question, as Home asks it ("OK to create
 *  library folder “Client notes”?"); several keep the keeper's count. */
function askLine(view: TaskView, waiting: { headline?: string }[]) {
  const [only] = waiting;
  if (waiting.length === 1 && only.headline) {
    const headline = only.headline;
    const second = headline.split(" ", 1)[0].slice(1);
    const lowered =
      second && second !== second.toLowerCase()
        ? headline
        : `${headline.charAt(0).toLowerCase()}${headline.slice(1)}`;
    return `OK to ${lowered}?`;
  }
  return view.waiting_on || waiting[0]?.headline || null;
}
