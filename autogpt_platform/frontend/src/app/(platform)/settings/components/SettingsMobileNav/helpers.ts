import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

export function billingAnswer(
  plan: OrgPlanResponse,
  orgName: string,
  isPlainMember: boolean,
) {
  switch (plan.state) {
    case "ended":
    case "grace":
      return "Plan ended";
    case "canceled":
      return "Plan canceled";
    case "none":
      return "No plan";
    case "active":
      return isPlainMember
        ? `${orgName} pays`
        : `${formatTierLabel(plan.tier) ?? "Team"} plan`;
    case "not_required":
      return undefined;
  }
}
