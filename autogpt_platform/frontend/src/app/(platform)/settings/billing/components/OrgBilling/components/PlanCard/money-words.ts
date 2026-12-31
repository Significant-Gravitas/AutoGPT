import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { plural, roughSpan } from "../../../../org-dates";
import { COMPANY_WIDE, teamName } from "../../../../org-places";
import type { CreditsPace } from "@/services/org-team/useCreditsPace";
import { displayName } from "@/components/contextual/PlanContact/owner-message";

const DAY_MS = 24 * 60 * 60_000;
const TOO_EARLY_DAYS = 7;
const NAMES_SHOWN = 3;

interface BalanceArgs {
  balanceCents: number;
  pace: CreditsPace;
  plan: OrgPlanResponse;
  now: Date;
}

export function balanceLine({ balanceCents, pace, plan, now }: BalanceArgs) {
  // A plan that is over is what stops the runs, whatever is left.
  if (plan.state === "canceled") return null;
  if (plan.state === "ended")
    return balanceCents > 0 ? "Not spent while it's ended" : null;
  if (balanceCents <= 0)
    return "Workflow runs are stopped until AutoGPT adds more";
  if (pace.centsPerDay === null) return null;
  if (pace.centsPerDay <= 0) return "Nothing used in the last 30 days";
  if (pace.ageInDays < TOO_EARLY_DAYS)
    return "Too early to say how long they last";

  // Not rounded: on the plan's last day, hours decide.
  const daysLeft = balanceCents / pace.centsPerDay;
  const planDaysLeft =
    plan.state === "active" && plan.ends_at
      ? (new Date(plan.ends_at).getTime() - now.getTime()) / DAY_MS
      : null;
  // None left once the end has passed and the plan wasn't read again yet.
  if (planDaysLeft !== null && planDaysLeft > 0 && daysLeft >= planDaysLeft)
    return "Enough for the rest of the plan at this pace";
  if (daysLeft < 1) return "Less than a day at this pace";
  return `About ${roughSpan(Math.round(daysLeft))} at this pace`;
}

// Null where refunds took back all that was used.
export function mostUsedLine({ teams, total_spent: total }: OrgSpend) {
  if (teams.length === 0) return "Nothing yet";
  if (total <= 0) return null;
  const [top] = teams;
  if (!top.team_id)
    return teams.length === 1
      ? `All ${COMPANY_WIDE.toLowerCase()}`
      : `${COMPANY_WIDE} used the most`;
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
