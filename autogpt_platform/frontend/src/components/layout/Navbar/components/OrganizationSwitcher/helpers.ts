import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import {
  formatPlanDay,
  formatPlanWeekday,
} from "@/services/org-team/plan-status";
import type { Org } from "@/services/org-team/store";

export const JUST_YOU = "Personal · just you";

/** What someone is in the organization: "You're" and this. */
export function roleOf(member: OrgMemberResponse) {
  if (member.is_owner) return "the owner";
  if (member.is_admin && member.is_billing_manager) {
    return "an admin and billing manager";
  }
  if (member.is_admin) return "an admin";
  if (member.is_billing_manager) return "a billing manager";
  return "a member";
}

// The number stays on its word's line.
export function membersText(count: number) {
  return count === 1 ? "1\u00a0member" : `${count}\u00a0members`;
}

/** The plan and who fills it: its seats for those the server tells of them,
 *  the members for everybody else. `endsSoonAt` is its end while the server
 *  warns of it, which it tells every member. */
export function planLine(
  plan: OrgPlanResponse | undefined,
  count: number,
  endsSoonAt: Date | null,
) {
  const members = membersText(count);
  if (!plan) return members;
  const name = `${formatTierLabel(plan.tier) ?? "Team"} plan`;
  switch (plan.state) {
    case "active":
      if (endsSoonAt) {
        return `${name}, last day ${formatPlanWeekday(endsSoonAt)} · ${members}`;
      }
      return plan.seats != null && plan.seats_in_use != null
        ? `${name} · ${plan.seats_in_use} of ${plan.seats} seats taken`
        : `${name} · ${members}`;
    case "grace":
    case "ended":
      return plan.ends_at
        ? `Plan ended ${formatPlanDay(plan.ends_at)} · ${members}`
        : `Plan ended · ${members}`;
    case "canceled":
      return `Plan canceled · ${members}`;
    case "none":
      return `No plan yet · ${members}`;
    case "not_required":
      return members;
  }
}

// The server refuses an invitation without a plan that counts
// (`assert_free_seat`, orgs/seats.py). Either answer about the plan can say so.
export function needsPlanToInvite(
  plan: OrgPlanResponse | undefined,
  status: OrgPlanStatus | null,
) {
  return (
    status?.state === "ended" ||
    (plan !== undefined && ["ended", "canceled", "none"].includes(plan.state))
  );
}

/** The line under an organization in the list. Of two with one name, it also
 *  says when each was made. */
export function rowLine(org: Org, orgs: Org[], now = new Date()) {
  const members = membersText(org.memberCount);
  const hasNamesake = orgs.some(
    (other) => other.id !== org.id && other.name.trim() === org.name.trim(),
  );
  if (!hasNamesake || !org.createdAt) return members;
  const createdAt = new Date(org.createdAt);
  const day = createdAt.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    ...(createdAt.getFullYear() === now.getFullYear()
      ? {}
      : { year: "numeric" }),
  });
  return `${members} · created ${day}`;
}

export interface Person {
  name?: string;
  handle?: string;
  avatarSrc?: string;
}
