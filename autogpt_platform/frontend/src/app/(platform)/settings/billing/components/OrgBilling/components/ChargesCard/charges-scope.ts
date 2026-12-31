import type { SpendDays } from "../../../../spend-days";
import { asQueryDate } from "@/services/org-team/query-date";
import type { HistoryPart } from "../../../AutomationCreditsTab/TransactionHistoryCard/useTransactionHistoryCard";
import { firstName } from "@/components/contextual/PlanContact/message";
import type { Transaction } from "../../../AutomationCreditsTab/TransactionHistoryCard/helpers";
import type { ManagedTeam } from "../../helpers";

// The team or the person a list of charges is narrowed to. A team without an
// id is the organization's own work.
export interface ChargesScope {
  team: { id: string | null; name: string } | null;
  person: { id: string; name: string; isYou: boolean } | null;
}

export function historyPart(
  scope: ChargesScope | null,
  days: SpendDays | null,
): HistoryPart {
  return {
    ...(scope?.team
      ? scope.team.id
        ? { team_id: scope.team.id }
        : { in_no_team: true }
      : {}),
    ...(scope?.person ? { initiated_by_user_id: scope.person.id } : {}),
    ...(days?.from ? { from: asQueryDate(days.from) } : {}),
    ...(days?.to ? { transaction_time: asQueryDate(days.to) } : {}),
  };
}

export function scopeHeading({ team, person }: ChargesScope) {
  if (person)
    return person.isYou
      ? "Your charges"
      : `${firstName(person.name)}'s charges`;
  if (!team) return "Latest charges";
  return team.id ? `${team.name}'s charges` : "Company-wide charges";
}

export function everyChargeLabel({ team, person }: ChargesScope) {
  if (person)
    return `Every charge by ${person.isYou ? "you" : firstName(person.name)}`;
  if (!team?.id) return "Every company-wide charge";
  return `Every charge in ${team.name}`;
}

// In a list of one team's charges the person says enough, and in a person's
// the team.
export function shownInRows(scope: ChargesScope | null) {
  return {
    person: !scope?.person,
    team: !scope?.team || Boolean(scope.person),
  };
}

// Someone who manages teams is also sent their own work elsewhere. All that
// others did is in a team they manage.
export function isInTeams(charge: Transaction, teams: ManagedTeam[]) {
  if (!charge.initiated_by_you) return true;
  return teams.some((team) => team.id === charge.team_id);
}
