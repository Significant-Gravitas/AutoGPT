import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

// Where the line stands, which decides what it says of an ended plan.
export type PlanLinePlace = "page" | "run" | "schedule" | "chat" | "connect";

export function planLineSentence(
  plan: OrgPlanResponse,
  orgName: string,
  place: PlanLinePlace,
) {
  if (plan.state === "none")
    return `${orgName} has no plan yet. Chats and workflows start when it has one.`;
  if (plan.state === "canceled")
    return `${orgName}'s plan was canceled. Chats and workflows start again with a new plan.`;

  const day = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  const ended = `${orgName}'s plan ended${day}`;
  switch (place) {
    case "page":
      return `${ended}. It's read-only for now, and everything is saved.`;
    case "run":
      return `${ended}. Runs start again when it's renewed.`;
    case "schedule":
      return `Paused while ${orgName}'s plan is ended. It runs again by itself once the plan is renewed.`;
    case "chat":
      return `${ended}. This chat is open to read, and everything is saved.`;
    case "connect":
      return `${ended}, so nothing new can be connected until it's renewed. Removing still works.`;
  }
}
