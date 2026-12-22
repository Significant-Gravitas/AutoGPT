import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

type BadgeVariant = "success" | "warning" | "error" | "info";

interface PlanView {
  title: string;
  badge: { label: string; variant: BadgeVariant };
  message: string;
  // What someone who can renew the plan reads after "Contact us", and what a
  // member asks the owner for.
  contactFor: string;
  askFor: string;
}

// A team organization's plan in words. `orgName` pays for it, so nobody
// there needs a plan of their own.
export function describePlan(plan: OrgPlanResponse, orgName: string): PlanView {
  const tier = formatTierLabel(plan.tier);
  const title = tier ? `${tier} plan` : "Your organization's plan";
  const endedOn = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";

  switch (plan.state) {
    case "active":
      return {
        title,
        badge: { label: "Active", variant: "success" },
        message: `${orgName} pays for everyone in it, so you don't need a plan of your own here.`,
        contactFor: "to change the plan, its seats or its last day.",
        askFor: "about changes to it",
      };
    case "grace":
      return {
        title,
        badge: { label: "Ended", variant: "warning" },
        message: `The plan ended${endedOn}.${
          plan.full_access_until
            ? ` Full access until ${formatPlanDay(plan.full_access_until)}.`
            : ""
        }`,
        contactFor: "to renew it.",
        askFor: "to renew it",
      };
    case "ended":
      return {
        title,
        badge: { label: "Ended", variant: "error" },
        message: `The plan ended${endedOn}. Workflows and chats are read-only until it's renewed.`,
        contactFor: "to renew it.",
        askFor: "to renew it",
      };
    case "canceled":
      return {
        title,
        badge: { label: "Canceled", variant: "error" },
        message: `${orgName}'s plan was canceled. Workflows and chats can't run until it has a new one.`,
        contactFor: "to start a new one.",
        askFor: "to start a new one",
      };
    case "none":
      return {
        title: "No plan yet",
        badge: { label: "Inactive", variant: "info" },
        message: `Workflows and chats can't run in ${orgName} until it has a plan. A plan of your own doesn't count here.`,
        contactFor: "to set one up.",
        askFor: "to set one up",
      };
  }
}

// The plan covers its members' usage while it is in effect.
export function isInEffect(plan: OrgPlanResponse) {
  return plan.state === "active" || plan.state === "grace";
}

export function seatsText(plan: OrgPlanResponse) {
  if (plan.seats == null) return null;
  return plan.seats_in_use == null
    ? `${plan.seats}`
    : `${plan.seats_in_use} of ${plan.seats} taken`;
}

// Null for a member, whom the server doesn't tell before the day has passed.
export function lastDayText(plan: OrgPlanResponse) {
  if (plan.state !== "active" || !plan.can_renew) return null;
  return plan.ends_at ? formatPlanDay(plan.ends_at) : "No end date";
}
