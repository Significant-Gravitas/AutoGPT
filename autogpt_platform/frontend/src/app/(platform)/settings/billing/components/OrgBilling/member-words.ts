import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import {
  formatComingPlanDay,
  formatPlanDay,
  hasStopped,
} from "@/services/org-team/plan-status";
import { itsOwnerAtStart } from "@/components/contextual/PlanContact/message";

import {
  describePlan,
  NEEDS_A_NEW_PLAN,
  type PlanView,
} from "./components/PlanCard/plan-words";
import { memberSentence, type PlanOwner } from "./helpers";

interface NoticeArgs {
  plan: OrgPlanResponse | undefined;
  // Where the coming last day is: the plan's own answer keeps it from members.
  status: OrgPlanStatus | null;
  orgName: string;
  owner: PlanOwner | null;
  now: Date;
}

interface Notice {
  badge: PlanView["badge"];
  sentence: string | null;
}

// Beside and under the page's title, for those who can't renew the plan. Once
// it has stopped, its card says it all.
export function memberNotice(args: NoticeArgs): Notice {
  const { plan, status, orgName, owner, now } = args;
  if (plan && hasStopped(plan)) return { badge: null, sentence: null };
  if (plan?.state === "grace") {
    const { badge, message } = describePlan(plan, orgName, now);
    return { badge, sentence: message };
  }
  if (plan?.state === "active" && status?.state === "ending" && status.ends_at)
    return {
      badge: {
        label: `Ends ${formatPlanDay(status.ends_at, now)}`,
        variant: "warning",
      },
      sentence: endingSentence(status, status.ends_at, args),
    };
  return { badge: null, sentence: memberSentence(orgName, owner) };
}

function endingSentence(
  status: OrgPlanStatus,
  endsAt: Date,
  { orgName, owner, now }: NoticeArgs,
) {
  const until = status.full_access_until;
  const hasGraceDays = until != null && new Date(until) > new Date(endsAt);
  return [
    `${orgName}'s plan ends on ${formatComingPlanDay(endsAt, now)}.`,
    hasGraceDays
      ? `Everything works until ${formatComingPlanDay(until, now)}.`
      : null,
    "After that it's read-only until renewed. Nothing you make will be deleted.",
    owner ? `${itsOwnerAtStart(owner.name)} looks after the plan.` : null,
  ]
    .filter(Boolean)
    .join(" ");
}

// The card of a plan that has stopped, for those who can't renew it.
export function describeStoppedPlan(
  plan: OrgPlanResponse,
  orgName: string,
  now: Date,
) {
  const { title, badge, message } = describePlan(plan, orgName, now);
  if (plan.state === "none")
    return {
      name: "Your organization's plan",
      badge,
      headline: `${orgName} has no plan yet`,
      message,
    };
  if (plan.state === "canceled")
    return {
      name: title,
      badge,
      headline: `${orgName}'s plan was canceled`,
      message: NEEDS_A_NEW_PLAN,
    };
  const day = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at, now)}` : "";
  return {
    name: title,
    badge,
    headline: `${orgName}'s plan ended${day}`,
    message:
      "Workflows and chats are read-only until it's renewed. Nothing was deleted, and you don't need a plan of your own.",
  };
}

// The owner, then the billing managers, then the other admins.
export function whoCanRenew(members: OrgMemberResponse[]) {
  return [
    ...members.filter((member) => member.is_owner),
    ...members.filter(
      (member) => member.is_billing_manager && !member.is_owner,
    ),
    ...members.filter(
      (member) =>
        member.is_admin && !member.is_billing_manager && !member.is_owner,
    ),
  ];
}

export function roleName(member: OrgMemberResponse) {
  if (member.is_owner) return "Owner";
  if (!member.is_billing_manager) return "Admin";
  return member.is_admin ? "Admin & billing" : "Billing manager";
}
