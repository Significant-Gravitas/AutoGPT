import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import type { ExpertsLabels } from "@/services/experts/experts-label";

// Copilot action-gate approvals bind exact arguments; auto-approve cannot apply.
export const COPILOT_GATE_NODE_PREFIX = "copilot-node-gate-";

export function isGateReview(nodeId: string | null | undefined) {
  return !!nodeId?.startsWith(COPILOT_GATE_NODE_PREFIX);
}

// A chat's reviews wait on the expert whose chat raised them, on Otto, or on
// the team when they came from more than one; only a workflow run is paused by
// its review.
export function waitingOnLine(
  groups: [string, PendingHumanReviewModel[]][],
  labels: ExpertsLabels,
) {
  const inChat = groups.every(
    ([nodeId, nodeReviews]) =>
      isGateReview(nodeId) || nodeReviews.every((r) => !r.graph_exec_id),
  );
  if (!inChat)
    return "This workflow is paused until you approve the step below. Check what it will do, and edit it if needed.";
  const experts = new Set(
    groups.flatMap(([, nodeReviews]) =>
      nodeReviews.map((r) => r.expert_name ?? null),
    ),
  );
  const [expert] = experts;
  const waiting =
    experts.size > 1
      ? labels.waiting
      : `${expert ?? AUTOPILOT_NAME} is waiting`;
  return `${waiting} for your approval before the action below.`;
}
