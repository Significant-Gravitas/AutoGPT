import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { formatPlanDay, readOnlyReason } from "@/services/org-team/plan-status";

// The warning ends with "Contact us to renew."; the others offer Renew to
// those who can renew (PlanRenewalAction).
export type BannerAction = "contact" | "renew";

interface BannerCopy {
  message: string;
  variant: "warning" | "error";
  action: BannerAction | null;
}

// What the active team organization's people read as its plan ends. Owners,
// admins and billing managers (can_renew) are warned before the end date and
// offered Renew; members are only told once it affects them.
export function getBannerCopy(status: OrgPlanStatus): BannerCopy | null {
  const { state, ends_at, full_access_until, can_renew } = status;
  if (!ends_at) return null;
  if (state === "ending") {
    if (!can_renew) return null;
    return {
      message: `${status.org_name}'s plan ends on ${formatPlanDay(ends_at)}.`,
      variant: "warning",
      action: "contact",
    };
  }
  if (state === "grace" && full_access_until) {
    return {
      message: `The plan ended on ${formatPlanDay(ends_at)}. Full access until ${formatPlanDay(full_access_until)}.`,
      variant: "warning",
      action: can_renew ? "renew" : null,
    };
  }
  if (state === "ended") {
    const ask = `Ask ${status.owner_name ?? "its owner"} to renew.`;
    return {
      message: can_renew
        ? readOnlyReason(status)
        : `${readOnlyReason(status)} ${ask}`,
      variant: "error",
      action: can_renew ? "renew" : null,
    };
  }
  return null;
}
