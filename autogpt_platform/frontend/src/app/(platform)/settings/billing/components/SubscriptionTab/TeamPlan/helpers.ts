import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

type BadgeVariant = "success" | "warning" | "error" | "info";

interface PlanView {
  title: string;
  badge: { label: string; variant: BadgeVariant } | null;
  message: string;
  // What someone who can renew the plan reads after "Contact us", and what a
  // member asks one of them for. None where there is no plan to manage.
  manage: { contactFor: string; askFor: string } | null;
}

const OWN_CONNECTION = "Chats on your own AI connection don't.";

// A team organization's plan in words. `orgName` pays for it, so nobody
// there needs a plan of their own. It says only what the server refuses
// (backend/data/entitlement.py): with payments off, nothing; without a plan,
// what runs on AutoGPT's models or runs a workflow, but not a chat on the
// person's own AI connection; once the plan has ended, everything.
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
        manage: {
          contactFor: "to change the plan, its seats or its last day.",
          askFor: "about changes to it",
        },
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
        manage: { contactFor: "to renew it.", askFor: "to renew it" },
      };
    case "ended":
      return {
        title,
        badge: { label: "Ended", variant: "error" },
        message: `The plan ended${endedOn}. Workflows and chats are read-only until it's renewed.`,
        manage: { contactFor: "to renew it.", askFor: "to renew it" },
      };
    case "canceled":
      return {
        title,
        badge: { label: "Canceled", variant: "error" },
        message: `${orgName}'s plan was canceled. Running workflows and chatting on AutoGPT's models need a new one. ${OWN_CONNECTION}`,
        manage: {
          contactFor: "to start a new one.",
          askFor: "to start a new one",
        },
      };
    case "none":
      return {
        title: "No plan yet",
        badge: { label: "Inactive", variant: "info" },
        message: `Running workflows and chatting on AutoGPT's models need a plan for ${orgName}. A plan of your own doesn't count here. ${OWN_CONNECTION}`,
        manage: { contactFor: "to set one up.", askFor: "to set one up" },
      };
    case "not_required":
      return {
        title: "No plan needed",
        badge: null,
        message: `Everyone in ${orgName} can run workflows and chat without a plan on this server.`,
        manage: null,
      };
  }
}

// Where there is usage to show: a plan in effect, or none needed.
export function hasUsage(plan: OrgPlanResponse) {
  return ["active", "grace", "not_required"].includes(plan.state);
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
