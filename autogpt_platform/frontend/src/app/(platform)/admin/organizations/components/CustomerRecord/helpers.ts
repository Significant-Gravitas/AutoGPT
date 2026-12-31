import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { getPlanName } from "../../../users/helpers";
import { formatLastDay } from "../../dates";
import { formatDollars } from "../../dollars";
import { isCanceled } from "../../plan";

/** Why the plan doesn't count now, or null when it does. */
export function describeNotInEffect(
  { name, plan }: OrgPlanSummary,
  now = new Date(),
) {
  const nothingNew = `so nothing new starts in ${name} and nobody can be invited.`;
  if (!plan) return `There's no plan, ${nothingNew}`;
  if (plan.in_effect) return null;
  if (isCanceled(plan)) return `The plan is canceled, ${nothingNew}`;
  if (plan.ends_at && plan.ends_at <= now) {
    return `The plan ended on ${formatLastDay(plan.ends_at)}, so ${name} is read-only and nobody can be invited.`;
  }
  return `The plan isn't in effect, ${nothingNew}`;
}

interface Fact {
  label: string;
  value: string;
  isWarning?: boolean;
}

export function getFacts(org: OrgPlanSummary): Fact[] {
  const { plan } = org;
  const inUse = org.seats_in_use.toLocaleString("en-US");
  const facts: (Fact | null)[] = [
    { label: "Plan", value: plan ? getPlanName(plan.tier) : "No plan" },
    {
      label: "Seats",
      value: plan
        ? `${inUse} of ${plan.seats.toLocaleString("en-US")} in use`
        : `${inUse} in use`,
      isWarning: plan !== null && org.seats_in_use > plan.seats,
    },
    plan
      ? {
          label: "Last day",
          value: plan.ends_at ? formatLastDay(plan.ends_at) : "No last day",
        }
      : null,
    { label: "Balance", value: formatDollars(org.balance) },
  ];
  return facts.filter((fact) => fact !== null);
}
