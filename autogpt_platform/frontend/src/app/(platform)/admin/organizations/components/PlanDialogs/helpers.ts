import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { pluralize } from "../../../users/helpers";
import { addYear, countDaysPast } from "../../dates";
import { isCanceled } from "../../plan";

const RENEW_DAYS_AHEAD = 30;

/** Fewer seats than are taken can be saved: nobody is removed, but nobody can
 * join either. */
export function describeTooFewSeats(org: OrgPlanSummary, seats: number) {
  if (seats >= org.seats_in_use) return null;
  const people = [pluralize(org.members, "member")];
  if (org.pending_invitations > 0) {
    people.push(pluralize(org.pending_invitations, "pending invitation"));
  }
  return `${pluralize(seats, "seat")} is fewer than the ${org.seats_in_use.toLocaleString("en-US")} in use: ${people.join(" and ")}. Nobody is removed, but new invitations and acceptances are refused until fewer seats are in use.`;
}

/** When the plan would stop if its last day moved a year on, or null when it
 * isn't up for that: it ends later than in 30 days, was canceled, or ended more
 * than a year ago. */
export function getRenewedEnd(
  plan: Pick<OrgPlanView, "ends_at" | "status"> | null,
  now = new Date(),
) {
  if (!plan?.ends_at || isCanceled(plan)) return null;
  if (-countDaysPast(plan.ends_at, now) > RENEW_DAYS_AHEAD) return null;
  const next = addYear(plan.ends_at);
  return next > now ? next : null;
}

/** "In 8 days", or "11 days ago". */
export function describeDistance(endsAt: Date | string, now = new Date()) {
  const days = countDaysPast(endsAt, now);
  if (days === 0) return "Today";
  return days > 0
    ? `${pluralize(days, "day")} ago`
    : `In ${pluralize(-days, "day")}`;
}
