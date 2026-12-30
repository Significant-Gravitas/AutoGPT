import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { daysToLastDay, plural, roughSpan } from "../../../../org-dates";
import { teamName } from "../../../../org-places";
import type { CreditsPace } from "../../../../useCreditsPace";
import { displayName } from "../../../PlanContact/owner-message";

const TOO_EARLY_DAYS = 7;
const NAMES_SHOWN = 3;

interface BalanceArgs {
  balanceCents: number;
  pace: CreditsPace;
  plan: OrgPlanResponse;
  now: Date;
}

export function balanceLine({ balanceCents, pace, plan, now }: BalanceArgs) {
  if (balanceCents <= 0)
    return "Workflow runs are stopped until AutoGPT adds more";
  if (plan.state === "ended") return "Not spent while it's ended";
  if (plan.state === "canceled" || pace.centsPerDay === null) return null;
  if (pace.centsPerDay <= 0) return "Nothing used in the last 30 days";
  if (pace.ageInDays < TOO_EARLY_DAYS)
    return "Too early to say how long they last";

  const daysLeft = Math.round(balanceCents / pace.centsPerDay);
  const planDaysLeft =
    plan.state === "active" && plan.ends_at
      ? daysToLastDay(plan.ends_at, now)
      : null;
  if (planDaysLeft !== null && daysLeft >= planDaysLeft)
    return "Enough for the rest of the plan at this pace";
  return `About ${roughSpan(Math.max(1, daysLeft))} at this pace`;
}

// Null where the most went on the organization's own work, which has no
// team's name to say it with, and where refunds took back all that was used.
export function mostUsedLine({ teams, total_spent: total }: OrgSpend) {
  if (teams.length === 0) return "Nothing yet";
  if (total <= 0) return null;
  const [top] = teams;
  if (!top.team_id) return null;
  const name = teamName(top);
  return teams.length === 1 ? `All in ${name}` : `${name} used the most`;
}

export function whoSeesBalance(members: OrgMemberResponse[]) {
  const names = [
    ...members.filter((member) => member.is_owner),
    ...members.filter(
      (member) => member.is_billing_manager && !member.is_owner,
    ),
  ].map(displayName);
  const shown = names.slice(0, NAMES_SHOWN);
  const rest = names.length - shown.length;
  return listNames(rest > 0 ? [...shown, plural(rest, "other")] : shown);
}

function listNames(names: string[]) {
  return new Intl.ListFormat("en-GB", { type: "conjunction" }).format(names);
}
