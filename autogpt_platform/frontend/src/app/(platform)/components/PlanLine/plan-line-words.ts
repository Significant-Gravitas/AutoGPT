import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { formatPlanDay } from "@/services/org-team/plan-status";

// Where the line stands, which decides what it says of an ended plan.
export type PlanLinePlace = "page" | "run" | "schedule" | "chat" | "connect";

interface Args {
  plan: OrgPlanResponse;
  orgName: string;
  place: PlanLinePlace;
  // The reader's chats run on their own AI connection, which needs no plan.
  doChatsWork: boolean;
}

export function planLineSentence({ plan, orgName, place, doChatsWork }: Args) {
  if (place === "connect")
    return `${nothingNew(plan, orgName, "connected")} Removing still works.`;
  const what = doChatsWork ? "Workflows" : "Chats and workflows";
  if (plan.state === "none")
    return `${orgName} has no plan yet. ${what} start when it has one.`;
  if (plan.state === "canceled")
    return `${orgName}'s plan was canceled. ${what} start again with a new plan.`;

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
  }
}

// "Acme has no plan yet, so nothing new can be connected until it has one."
export function nothingNew(
  plan: OrgPlanResponse,
  orgName: string,
  what: "connected" | "turned on",
) {
  if (plan.state === "none")
    return `${orgName} has no plan yet, so nothing new can be ${what} until it has one.`;
  if (plan.state === "canceled")
    return `${orgName}'s plan was canceled, so nothing new can be ${what} until it has a new one.`;
  const day = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  return `${orgName}'s plan ended${day}, so nothing new can be ${what} until it's renewed.`;
}
