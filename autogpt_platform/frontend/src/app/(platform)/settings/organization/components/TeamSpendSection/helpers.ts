import type { OrgSpendView } from "@/app/api/__generated__/models/orgSpendView";
import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";

// total_spent arrives as integer credits (cents), matching useCredits'
// formatCredits — 100 == $1.00.
export function formatSpend(cents: number): string {
  const value = Math.abs(cents);
  const sign = cents < 0 ? "-" : "";
  return `${sign}$${(value / 100).toFixed(2)}`;
}

const DESCRIPTIONS: Record<OrgSpendView, string> = {
  own: "Credits your work in this organization has used, by team.",
  teams:
    "Credits used in the teams you manage, by person, and your own use elsewhere in this organization.",
  org: "Credits used across this organization, by team and by the person whose work it was.",
  billing:
    "Credits used across this organization, by team and by the person whose work it was.",
};

const EMPTY: Record<OrgSpendView, string> = {
  own: "Your work in this organization hasn't used any credits yet.",
  teams: "Nothing in your teams has used credits yet.",
  org: "No spend recorded yet.",
  billing: "No spend recorded yet.",
};

export function spendDescription(view: OrgSpendView) {
  return DESCRIPTIONS[view];
}

export function emptySpendMessage(view: OrgSpendView) {
  return EMPTY[view];
}

export function teamLabel(team: TeamSpend) {
  if (!team.team_id) return "Organization";
  return team.team_name ?? "Team";
}

export function personLabel(person: PersonSpend) {
  if (person.is_you) return "You";
  if (person.name) return person.name;
  return person.user_id ? "Deleted account" : "No one recorded";
}

export function chargeCount(count: number) {
  return count === 1 ? "1 charge" : `${count} charges`;
}
