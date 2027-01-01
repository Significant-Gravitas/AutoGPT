import {
  formatPlanDay,
  type StoppedPlan,
} from "@/services/org-team/plan-status";

// Where the line stands, which decides what it says of an ended plan.
export type PlanLinePlace =
  | "page"
  // Pages that say what is off on them (CAN_BE), not that chats and workflows are.
  | "files"
  | "skills"
  // Settings > Memory, where the reader's chats go on.
  | "memory"
  | "submissions"
  | "run"
  | "schedule"
  | "chat"
  | "connect"
  // Where a service is connected and nothing is removed.
  | "get"
  // Under the switches for what an expert may use.
  | "switches";

// Whether the line there depends on what the reader's chats run on. By a
// Connect, under the switches and on Files, skills and submissions it says
// nothing of chats, and in a chat that is off it is known.
export function dependsOnConnection(place: PlanLinePlace) {
  return !(
    place in CAN_BE || ["connect", "get", "switches", "chat"].includes(place)
  );
}

// The page's own line, and not one under a control.
export function speaksForThePage(place: PlanLinePlace) {
  return place in CAN_BE || place === "page" || place === "chat";
}

interface Args {
  plan: StoppedPlan;
  orgName: string;
  place: PlanLinePlace;
  // Known to be off: not on the reader's own AI connection, which needs no
  // plan, nor when it can't be read what their chats run on.
  areChatsOff: boolean;
}

export function planLineSentence({ plan, orgName, place, areChatsOff }: Args) {
  const stopped = whatStopped(plan, orgName);
  if (place === "connect" || place === "get") {
    const nothingNew = `${stopped}, so nothing new can be connected until ${WHEN_BACK[plan.state]}.`;
    return place === "get" ? nothingNew : `${nothingNew} Removing still works.`;
  }
  if (place === "switches")
    return `${stopped}, so nothing new can be turned on until ${WHEN_BACK[plan.state]}. Turning one off still works.`;

  const canBe = CAN_BE[place];
  if (canBe && plan.state === "none")
    return `${stopped}. ${canBe} when it has one.`;
  if (canBe && plan.state === "canceled")
    return `${stopped}. ${canBe} again with a new plan.`;

  const what = areChatsOff ? "Chats and workflows" : "Workflows";
  if (plan.state === "none")
    return `${stopped}. ${what} start when it has one.`;
  if (plan.state === "canceled")
    return `${stopped}. ${what} start again with a new plan.`;

  switch (place) {
    case "page":
    case "files":
    case "skills":
    case "memory":
    case "submissions":
      return `${stopped}. It's read-only for now, and everything is saved.`;
    case "run":
      return `${stopped}. Runs start again when it's renewed.`;
    case "schedule":
      return `Paused because ${stopped}. It runs again by itself once the plan is renewed.`;
    case "chat":
      return `${stopped}. This chat is open to read, and everything is saved.`;
  }
}

const CAN_BE: Partial<Record<PlanLinePlace, string>> = {
  files: "Files can be added",
  skills: "Skills can be added, changed and published",
  memory: "Skills can be changed",
  submissions: "Workflows can be submitted",
};

const WHEN_BACK: Record<StoppedPlan["state"], string> = {
  ended: "it's renewed",
  none: "it has one",
  canceled: "it has a new one",
};

// What the builder holds that the server doesn't: changes to a saved workflow,
// or a whole one that was never saved.
export type UnsavedWork = "changes" | "workflow";

// The builder's line while there is unsaved work. It stays in the browser for a
// day, and what was never saved is only found again in the same tab.
export function unsavedWorkSentence(
  plan: StoppedPlan,
  orgName: string,
  unsaved: UnsavedWork,
) {
  const stopped = whatStopped(plan, orgName);
  return unsaved === "changes"
    ? `${stopped}, so your changes can't be saved. They stay in this browser for up to a day.`
    : `${stopped}, so this workflow can't be saved. It stays in this tab for up to a day.`;
}

// The grey words in a field that is off: "Chats start", "Search starts". "Again"
// only where there was a plan before.
export function startsWhen(
  whatStarts: string,
  { state }: StoppedPlan,
  orgName: string,
) {
  if (state === "ended") return `${whatStarts} again when the plan is renewed`;
  if (state === "canceled")
    return `${whatStarts} again when ${orgName} has a plan`;
  return `${whatStarts} when ${orgName} has a plan`;
}

// In place of a schedule's next run.
export function pausedUntil({ state }: StoppedPlan, orgName: string) {
  return state === "ended"
    ? "Paused until the plan is renewed"
    : `Paused until ${orgName} has a plan`;
}

function whatStopped(plan: StoppedPlan, orgName: string) {
  if (plan.state === "none") return `${orgName} has no plan yet`;
  if (plan.state === "canceled") return `${orgName}'s plan was canceled`;
  const day = plan.ends_at ? ` on ${formatPlanDay(plan.ends_at)}` : "";
  return `${orgName}'s plan ended${day}`;
}
