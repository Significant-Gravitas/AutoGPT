import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

export type BillingSide = "org" | "you";

const LONG_NAME_IN_SENTENCE = 24;
const LONG_NAME_IN_TAB = 16;

export function orgSideSentence(orgName: string) {
  const who =
    orgName.length > LONG_NAME_IN_SENTENCE ? "your organization" : orgName;
  return `What ${who} has, where it went, and your own use.`;
}

export function memberSentence(orgName: string, ownerName: string | null) {
  const pays = `${orgName} pays for you here, so you don't need a plan of your own.`;
  return ownerName ? `${pays} ${ownerName} looks after the plan.` : pays;
}

export function orgTabLabel(orgName: string) {
  return orgName.length > LONG_NAME_IN_TAB ? "Organization" : orgName;
}

export interface ManagedTeam {
  id: string;
  name: string;
  isAdmin: boolean;
}

export function teamTabLabel(teams: ManagedTeam[]) {
  if (teams.length !== 1) return "Your teams";
  return teams[0].name.length > LONG_NAME_IN_TAB ? "Your team" : teams[0].name;
}

// A team's own billing manager sees its spend without being its admin.
export function teamSideClosing(teams: ManagedTeam[]) {
  const names = new Intl.ListFormat("en-GB", { type: "conjunction" }).format(
    teams.map((team) => team.name),
  );
  const isAdminOfAll = teams.length > 0 && teams.every((team) => team.isAdmin);
  const why = isAdminOfAll
    ? `You're a team admin of ${names}`
    : `You manage billing for ${names || "your teams"}`;
  return `${why}, so you see everyone's work there. Your own work in other teams is on "Your use".`;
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
