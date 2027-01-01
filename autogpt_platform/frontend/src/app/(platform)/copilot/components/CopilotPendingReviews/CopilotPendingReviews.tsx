"use client";

import { useEffect, useRef } from "react";
import { PendingReviewsList } from "@/components/organisms/PendingReviewsList/PendingReviewsList";
import { COPILOT_GATE_NODE_PREFIX } from "@/components/organisms/PendingReviewsList/helpers";
import { useCopilotChatActions } from "../CopilotChatActionsProvider/useCopilotChatActions";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { toastSendFailure } from "../../helpers/sendFailureToast";
import type { ExpertIdentity } from "../../useExpertMap";
import type { RunReviewTarget } from "../ChatMessagesContainer/helpers";
import { ApprovalQueue } from "../ApprovalQueue/ApprovalQueue";
import { isGateReview, toApprovalItem } from "../ApprovalQueue/helpers";
import { waitsUntil } from "@/services/org-team/plan-status";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useCopilotPendingReviews } from "./useCopilotPendingReviews";

type Props = {
  organizationId: string | null;
  teamId: string | null;
  // The plan's line is on the page, by its own word (`onShownChange`), or the
  // chat's other box says it.
  hasPlanLine?: boolean;
  // How many wait in the other box, which leaves the plan's note to this one.
  alsoWaiting?: number;
  // Null until the list is in.
  onWaitingChange?: (count: number | null) => void;
} & (
  | { runs: RunReviewTarget[] }
  | {
      chatSessionId: string;
      pollWhileEmpty?: boolean;
      refetchKey?: number;
      expertName?: string | null;
      // Its avatar in the review dialog.
      expert?: ExpertIdentity | null;
    }
);

/**
 * Renders the chat's pending reviews, or those of the agent runs it started:
 * held AutoPilot calls in one "Waiting for you" queue, oldest first, and
 * every block, MCP or run review in one consolidated list.
 */
export function CopilotPendingReviews(props: Props) {
  const { onSend, onBackendTurn } = useCopilotChatActions();
  const { hasPlanLine = false, alsoWaiting = 0, onWaitingChange } = props;
  const runs = "runs" in props ? props.runs : null;
  const expertName = "expertName" in props ? props.expertName : null;
  const expert = ("expert" in props ? props.expert : null) ?? null;
  const { pendingReviews, answeredReviews, refetch, isLoading } =
    useCopilotPendingReviews(props);

  const heldReviews = pendingReviews
    .filter(isGateReview)
    .sort((a, b) => +new Date(a.created_at) - +new Date(b.created_at));
  const otherReviews = pendingReviews.filter(
    (r) => !r.node_exec_id.startsWith(COPILOT_GATE_NODE_PREFIX),
  );

  const { stoppedPlan, orgName, offReason } = useOrgWork(props.organizationId);
  // Said once for all that waits here, under the last of it.
  const waiting = pendingReviews.length;
  const planNote =
    stoppedPlan && !hasPlanLine && waiting > 0
      ? waitsUntil(stoppedPlan, orgName, waiting + alsoWaiting)
      : null;

  const knownWaiting = isLoading && waiting === 0 ? null : waiting;
  useEffect(() => {
    onWaitingChange?.(knownWaiting);
    return () => onWaitingChange?.(null);
  }, [knownWaiting, onWaitingChange]);

  // The cards leave the screen with their chat. An answer that lands later
  // must not make the chat now open look for a turn it doesn't have; the
  // card's own chat finds its turn when it opens again.
  const isMountedRef = useRef(true);
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  function followTurn() {
    if (isMountedRef.current) onBackendTurn?.();
  }

  async function handleHeldCallAnswered(turnFollows: boolean) {
    await refetch();
    if (turnFollows) followTurn();
  }

  async function handleReviewComplete() {
    const shownRuns = runIDs(otherReviews);
    const decidedRuns = shownRuns.length
      ? shownRuns
      : (runs ?? []).map((run) => run.graphExecId);
    // Brief delay for the server to propagate the approval
    await new Promise((resolve) => setTimeout(resolve, 500));
    const remaining = (await refetch()).filter(
      (r) => !r.node_exec_id.startsWith(COPILOT_GATE_NODE_PREFIX),
    );

    if (remaining.length > 0) return;

    // Graph executions auto-resume after approval; chat reviews need resume_capability.
    const many = decidedRuns.length > 1;
    const message = runs
      ? `All pending reviews have been processed. ` +
        `The workflow execution${many ? "s" : ""} will resume automatically for approved reviews. ` +
        `Use view_agent_output with ${decidedRuns.map((id) => `execution_id="${id}"`).join(", ")} to check the result${many ? "s" : ""}.`
      : `All pending reviews have been processed. ` +
        `For any approved reviews, call resume_capability with the corresponding review_id to execute them. ` +
        `For rejected reviews, no further action is needed.`;
    const recovery = runs
      ? "saved review decisions still apply. Open the workflow run to check its status"
      : "saved review decisions still apply. Check the chat before asking Otto to continue";

    try {
      await onSend(message);
    } catch (error) {
      toastSendFailure({
        title: "Couldn't send the review follow-up",
        error,
        recovery,
        organizationId: props.organizationId,
      });
    }
  }

  return (
    <div className="flex flex-col gap-2 py-2 empty:hidden">
      <ApprovalQueue
        items={heldReviews.map(toApprovalItem)}
        reviews={heldReviews}
        answered={answeredReviews}
        expertName={expertName}
        offReason={offReason}
        planNote={otherReviews.length > 0 ? null : planNote}
        expert={
          expert
            ? {
                id: expert.id,
                name: expert.name,
                role: expert.role ?? "",
                avatar_url: expert.avatarUrl,
              }
            : null
        }
        onAnswered={handleHeldCallAnswered}
        onContinued={followTurn}
      />
      {otherReviews.length > 0 && (
        <PendingReviewsList
          reviews={otherReviews}
          onReviewComplete={handleReviewComplete}
          planNote={planNote}
        />
      )}
    </div>
  );
}

function runIDs(reviews: PendingHumanReviewModel[]) {
  return [
    ...new Set(
      reviews.flatMap((r) => (r.graph_exec_id ? [r.graph_exec_id] : [])),
    ),
  ];
}
