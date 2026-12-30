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

  const ended = whatStopped(plan, orgName);
  switch (place) {
    case "page":
      return `${ended}. It's read-only for now, and everything is saved.`;
    case "run":
      return `${ended}. Runs start again when it's renewed.`;
    case "schedule":
      return `Paused because ${ended}. It runs again by itself once the plan is renewed.`;
    case "chat":
      return `${ended}. This chat is open to read, and everything is saved.`;
    case "connect":
      return `${ended}, so nothing new can be connected until it's renewed. Removing still works.`;
  }
}

// What the builder holds that the server doesn't: changes to a saved workflow,
// or a whole one that was never saved.
export type UnsavedWork = "changes" | "workflow";

// The builder's line while there is unsaved work. It stays in the browser for a
// day, and what was never saved is only found again in the same tab.
export function unsavedWorkSentence(
  plan: OrgPlanResponse,
  orgName: string,
  unsaved: UnsavedWork,
) {
  const stopped = whatStopped(plan, orgName);
  return unsaved === "changes"
    ? `${stopped}, so your changes can't be saved. They stay in this browser for up to a day.`
    : `${stopped}, so this workflow can't be saved. It stays in this tab for up to a day.`;
}

function whatStopped(plan: OrgPlanResponse, orgName: string) {
  if (plan.state === "none") return `${orgName} has no plan yet`;
  if (plan.state === "canceled") return `${orgName}'s plan was canceled`;
  const day = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  return `${orgName}'s plan ended${day}`;
}
