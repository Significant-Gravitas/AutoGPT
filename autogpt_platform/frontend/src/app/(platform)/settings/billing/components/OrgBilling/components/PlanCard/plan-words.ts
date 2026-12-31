import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import {
  formatComingPlanDay,
  formatPlanDay,
  isPlanEnding,
} from "@/services/org-team/plan-status";

import { daysToLastDay, roughSpan } from "../../../../org-dates";

type BadgeVariant = "success" | "warning" | "error" | "info";

export interface PlanView {
  title: string;
  badge: { label: string; variant: BadgeVariant } | null;
  message: string;
}

const OWN_CONNECTION = "Chats on your own AI connection don't.";
export const NEEDS_A_NEW_PLAN = `Running workflows and chatting on AutoGPT's models need a new one. ${OWN_CONNECTION}`;

// A team organization's plan in words. It says only what the server refuses
// (backend/data/entitlement.py): with payments off, nothing; without a plan,
// what runs on AutoGPT's models or runs a workflow, but not a chat on the
// person's own AI connection; once the plan has ended, everything.
export function describePlan(
  plan: OrgPlanResponse,
  orgName: string,
  now: Date,
): PlanView {
  const tier = formatTierLabel(plan.tier);
  const title = tier ? `${tier} plan` : "Your organization's plan";
  const endedOn = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at, now)}` : "";

  switch (plan.state) {
    case "active":
      return plan.ends_at && isPlanEnding(plan.ends_at, now)
        ? {
            title,
            badge: {
              label: `Ends ${formatPlanDay(plan.ends_at, now)}`,
              variant: "warning",
            },
            message: `${orgName}'s plan ends ${countdown(daysToLastDay(plan.ends_at, now))}. After ${formatComingPlanDay(plan.full_access_until ?? plan.ends_at, now)}, workflows and chats are read-only until it's renewed. Nothing is deleted.`,
          }
        : {
            title,
            badge: { label: "Active", variant: "success" },
            message: `${orgName} pays for everyone in it, so you don't need a plan of your own here.`,
          };
    case "grace":
      return {
        title,
        badge: { label: "Ended", variant: "warning" },
        message: `The plan ended${endedOn}. ${
          plan.full_access_until
            ? `Everything works until ${formatPlanDay(plan.full_access_until, now)}. After that, workflows`
            : "Workflows"
        } and chats are read-only until it's renewed.`,
      };
    case "ended":
      return {
        title,
        badge: { label: "Ended", variant: "error" },
        message: `${orgName}'s plan ended${endedOn}. Workflows and chats are read-only until it's renewed. Nothing was deleted.`,
      };
    case "canceled":
      return {
        title,
        badge: { label: "Canceled", variant: "error" },
        message: `${orgName}'s plan was canceled. ${NEEDS_A_NEW_PLAN}`,
      };
    case "none":
      return {
        title: "No plan yet",
        badge: { label: "Inactive", variant: "info" },
        message: `Running workflows and chatting on AutoGPT's models need a plan for ${orgName}. A plan of your own doesn't count here. ${OWN_CONNECTION}`,
      };
    case "not_required":
      return {
        title: "No plan needed",
        badge: null,
        message: `Everyone in ${orgName} can run workflows and chat without a plan on this server.`,
      };
  }
}

function countdown(days: number) {
  if (days <= 0) return "today";
  return days === 1 ? "tomorrow" : `in ${days} days`;
}

export function lastDayFact(endsAt: Date | string, now: Date) {
  const days = daysToLastDay(endsAt, now);
  return {
    value:
      new Date(endsAt) > now
        ? formatComingPlanDay(endsAt, now)
        : formatPlanDay(endsAt, now),
    line: distance(days),
  };
}

function distance(days: number) {
  if (days === 0) return "Today";
  if (days === 1) return "Tomorrow";
  if (days === -1) return "Yesterday";
  return days > 0 ? `In ${roughSpan(days)}` : `${roughSpan(-days)} ago`;
}

export function updatedText(updatedAt: number, now: number) {
  const minutes = Math.floor((now - updatedAt) / 60_000);
  return minutes < 1 ? "Updated just now" : `Updated ${minutes} min ago`;
}
