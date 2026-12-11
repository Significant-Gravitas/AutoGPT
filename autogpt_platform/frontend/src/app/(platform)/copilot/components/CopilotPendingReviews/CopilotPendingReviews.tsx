"use client";

import { toast } from "@/components/molecules/Toast/use-toast";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import {
  type GroupDecision,
  PendingReviewsList,
} from "@/components/organisms/PendingReviewsList/PendingReviewsList";
import { COPILOT_GATE_NODE_PREFIX } from "@/components/organisms/PendingReviewsList/helpers";
import { useCopilotChatActions } from "../CopilotChatActionsProvider/useCopilotChatActions";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { ExpertIdentity } from "../../useExpertMap";
import type { RunReviewTarget } from "../ChatMessagesContainer/helpers";
import { ApprovalQueue } from "../ApprovalQueue/ApprovalQueue";
import { isGateReview, toApprovalItem } from "../ApprovalQueue/helpers";
import {
  answeredMessage,
  hasUnheardAnswers,
  notedMessage,
  setUnheardAnswers,
} from "./helpers";
import { useCopilotPendingReviews } from "./useCopilotPendingReviews";

type Props =
  | { runs: RunReviewTarget[] }
  | {
      chatSessionId: string;
      pollWhileEmpty?: boolean;
      refetchKey?: number;
      expertName?: string | null;
      // Its avatar in the review dialog.
      expert?: ExpertIdentity | null;
    };

/**
 * Renders the chat's pending reviews, or those of the agent runs it started:
 * held AutoPilot calls in one "Waiting for you" queue, oldest first, and
 * every block, MCP or run review in one consolidated list.
 */
export function CopilotPendingReviews(props: Props) {
  const { onSend, onBackendTurn, assistantName } = useCopilotChatActions();
  const runs = "runs" in props ? props.runs : null;
  const chatSessionId = "chatSessionId" in props ? props.chatSessionId : null;
  const expertName = "expertName" in props ? props.expertName : null;
  const expert = ("expert" in props ? props.expert : null) ?? null;
  const { pendingReviews, answeredReviews, refetch } =
    useCopilotPendingReviews(props);

  const heldReviews = pendingReviews
    .filter(isGateReview)
    .sort((a, b) => +new Date(a.created_at) - +new Date(b.created_at));
  const otherReviews = pendingReviews.filter(
    (r) => !r.node_exec_id.startsWith(COPILOT_GATE_NODE_PREFIX),
  );

  // The answer is already in, so a send that fails hands the note back.
  async function say(message: string) {
    try {
      await onSend(message);
    } catch {
      toast({
        title: "Your answer was saved, but your note wasn't sent",
        description: `Send it as a message: ${message.split("\n\n")[0]}`,
        variant: "destructive",
      });
    }
  }

  async function handleHeldCallAnswered(
    turnFollows: boolean,
    said: string | null,
  ) {
    await refetch();
    if (said) await say(said);
    else if (turnFollows) onBackendTurn?.();
  }

  async function handleReviewComplete(decision?: GroupDecision) {
    const shownRuns = runIDs(otherReviews);
    const decidedRuns = shownRuns.length
      ? shownRuns
      : (runs ?? []).map((run) => run.graphExecId);
    // Brief delay for the server to propagate the approval
    await new Promise((resolve) => setTimeout(resolve, 500));
    const remaining = (await refetch()).filter(
      (r) => !r.node_exec_id.startsWith(COPILOT_GATE_NODE_PREFIX),
    );

    const left = remaining.length > 0;
    const othersAnswered = hasUnheardAnswers(chatSessionId);
    // A note is never held back: kept only here, leaving the chat would lose it.
    if (decision?.note) {
      setUnheardAnswers(chatSessionId, left && othersAnswered);
      await say(
        notedMessage(decision, {
          left,
          othersAnswered,
          decidedRuns: runs ? decidedRuns : null,
        }),
      );
      return;
    }
    setUnheardAnswers(chatSessionId, left && (othersAnswered || !!decision));
    if (!left) onSend(answeredMessage(runs ? decidedRuns : null));
  }

  return (
    <div className="flex flex-col gap-2 py-2 empty:hidden">
      <ApprovalQueue
        items={heldReviews.map(toApprovalItem)}
        reviews={heldReviews}
        answered={answeredReviews}
        expertName={expertName}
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
        onContinued={() => onBackendTurn?.()}
      />
      {otherReviews.length > 0 && (
        <PendingReviewsList
          reviews={otherReviews}
          onReviewComplete={handleReviewComplete}
          noteFor={expertName ?? assistantName ?? AUTOPILOT_NAME}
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
