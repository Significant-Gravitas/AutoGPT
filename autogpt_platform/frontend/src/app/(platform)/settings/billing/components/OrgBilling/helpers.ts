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
