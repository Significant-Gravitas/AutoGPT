import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

export type BillingSide = "org" | "you";

const LONG_NAME_IN_SENTENCE = 24;
const LONG_NAME_IN_TAB = 16;

export function orgSideSentence(orgName: string) {
  const who =
    orgName.length > LONG_NAME_IN_SENTENCE ? "your organization" : orgName;
  return `What ${who} has, where it went, and your own use.`;
}

// The owner as the plan names them, by a name on record or without one.
export interface PlanOwner {
  name: string | null;
}

export function memberSentence(orgName: string, owner: PlanOwner | null) {
  const pays = `${orgName} pays for you here, so you don't need a plan of your own.`;
  return owner
    ? `${pays} ${owner.name ?? "Its owner"} looks after the plan.`
    : pays;
}

export function orgTabLabel(orgName: string) {
  return orgName.length > LONG_NAME_IN_TAB ? "Organization" : orgName;
}

export interface ManagedTeam {
  id: string;
  name: string;
  isAdmin: boolean;
}

// Whether somebody manages teams, and which. "unnamed" is someone who does,
// while it can't be told which they are: then no team is named, and nothing is
// left out as belonging elsewhere.
export type Managing =
  | { state: "loading" }
  | { state: "none" }
  | { state: "unnamed" }
  | { state: "named"; teams: ManagedTeam[] };

export type ManagesTeams = Extract<Managing, { state: "unnamed" | "named" }>;

export function teamTabLabel(managing: ManagesTeams) {
  if (managing.state === "unnamed" || managing.teams.length !== 1)
    return "Your teams";
  const { teams } = managing;
  return teams[0].name.length > LONG_NAME_IN_TAB ? "Your team" : teams[0].name;
}

// A team's own billing manager sees its spend without being its admin.
export function teamSideClosing(managing: ManagesTeams) {
  return `${whyTheySeeIt(managing)}, so you see everyone's work there. Your own work in other teams is on "Your use".`;
}

function whyTheySeeIt(managing: ManagesTeams) {
  if (managing.state === "unnamed") return "You manage billing for your teams";
  const names = new Intl.ListFormat("en-GB", { type: "conjunction" }).format(
    managing.teams.map((team) => team.name),
  );
  return managing.teams.every((team) => team.isAdmin)
    ? `You're a team admin of ${names}`
    : `You manage billing for ${names}`;
}

// Where there is an allowance to show: a plan in effect, or none needed.
export function hasAllowance(plan: OrgPlanResponse | undefined) {
  if (!plan) return false;
  return ["active", "grace", "not_required"].includes(plan.state);
}

export const SPEND_CARD_ID = "where-the-credits-went";
export const CHARGES_ID = "charges";

export function showCard(id: string) {
  const card = document.getElementById(id);
  card?.scrollIntoView({ block: "start" });
  card?.focus({ preventScroll: true });
}

export const ORG_SIDE_CLOSING =
  "Credits pay for workflow runs and paid tools. $1 is 100 credits. Chats use each person's allowance.";
export const OWN_SIDE_CLOSING =
  "A plan of your own lives in your personal account.";
