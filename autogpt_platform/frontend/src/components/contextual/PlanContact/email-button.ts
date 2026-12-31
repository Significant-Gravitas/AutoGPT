import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { isPlanEnding } from "@/services/org-team/plan-status";

import type { EmailNeed } from "./autogpt-message";

// The plan is about to end, has ended or is missing: its card then holds the
// button, in place of the page's header.
export function needsAttention(plan: OrgPlanResponse) {
  if (plan.state === "not_required") return false;
  return plan.state !== "active" || isEnding(plan);
}

function isEnding({ state, ends_at: endsAt }: OrgPlanResponse) {
  return state === "active" && endsAt != null && isPlanEnding(endsAt);
}

export function emailButton(plan: OrgPlanResponse): {
  label: string;
  need: EmailNeed;
} {
  if (plan.state === "canceled")
    return { label: "Email AutoGPT to start a new one", need: "seats" };
  if (plan.state === "none")
    return { label: "Email AutoGPT to set one up", need: "seats" };
  return needsAttention(plan)
    ? { label: "Email AutoGPT to renew", need: "time" }
    : { label: "Email AutoGPT", need: "seats" };
}
