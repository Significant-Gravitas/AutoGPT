import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";

import { formatCents } from "../../../../helpers";
import {
  COMPANY_WIDE,
  DELETED_TEAM,
  NOBODY,
  withYou,
} from "../../../../org-places";
import type { SpendDays } from "../../../../spend-days";

interface LineArgs {
  cents: number;
  days: SpendDays;
  // This month is held against the same days a month ago, once they are read.
  before: { cents: number; label: string } | null;
  isFirstMonth: boolean;
  orgName: string;
}

export function spendLine(args: LineArgs) {
  const { cents, days, before, isFirstMonth, orgName } = args;
  const spent = `${formatCents(cents)} ${days.when}`;
  if (isFirstMonth) return `${spent} · ${orgName}'s first month`;
  return before ? `${spent} · ${difference(cents, before)}` : spent;
}

function difference(cents: number, before: { cents: number; label: string }) {
  const more = cents - before.cents;
  if (more === 0) return `The same as ${before.label}`;
  return `${formatCents(Math.abs(more))} ${more > 0 ? "more" : "less"} than ${before.label}`;
}

export function peopleCount(count: number) {
  return count === 1 ? "1 person used credits" : `${count} people used credits`;
}

export function placeName(team: TeamSpend, orgName: string) {
  return team.team_id ? team.team_name || DELETED_TEAM : orgName;
}

export function placeNote(team: TeamSpend, isGeneral: boolean) {
  if (!team.team_id) return COMPANY_WIDE;
  return isGeneral ? "Everyone" : undefined;
}

export function personName(person: PersonSpend) {
  return person.user_id ? withYou(person.name, person.is_you) : NOBODY;
}
