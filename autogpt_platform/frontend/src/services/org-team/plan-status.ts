import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";

// Renewing a team plan is a sales conversation: sales invoices the company,
// then AutoGPT staff extend the plan. The same address the plan footer's
// "Talk to sales" uses.
export const RENEW_PLAN_URL = "mailto:sales@agpt.co";

// Plan dates are UTC days, as the admin's Team plans page writes them: a plan
// counts until its end, so its last day is the UTC day just before.
function lastDayOf(timestamp: Date | string) {
  return new Date(new Date(timestamp).getTime() - 1);
}

export function formatPlanDay(timestamp: Date | string, now = new Date()) {
  const day = lastDayOf(timestamp);
  return day.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
    ...(day.getUTCFullYear() === now.getUTCFullYear()
      ? {}
      : { year: "numeric" }),
  });
}

// The server warns of the end this long before (`org_plan_status.py`).
const ENDING_WARNING_MS = 14 * 24 * 60 * 60_000;

export function isPlanEnding(endsAt: Date | string, now = new Date()) {
  return new Date(endsAt).getTime() - now.getTime() <= ENDING_WARNING_MS;
}

// A last day still to come: with its weekday once the end is near, which then
// says enough without the year.
export function formatComingPlanDay(
  timestamp: Date | string,
  now = new Date(),
) {
  return isPlanEnding(timestamp, now)
    ? formatPlanWeekday(timestamp)
    : formatPlanDay(timestamp, now);
}

/** The plan's last day with its weekday: "Thu, Dec 31". */
export function formatPlanWeekday(timestamp: Date | string) {
  return lastDayOf(timestamp).toLocaleDateString("en-US", {
    weekday: "short",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

// Staff can extend or end a plan at any time, so a page left open asks again
// this often; it asks right after the plan's own next boundary too.
const PLAN_STATUS_POLL_MS = 5 * 60_000;
const BOUNDARY_GRACE_MS = 1_000;

// How long until the status should be asked again: just after the end date
// or the end of the grace days, whichever comes next, and never later than
// the poll. A page that redraws in the second after a boundary still waits for
// the rest of that second, not for the poll.
export function msUntilPlanStatusChanges(
  status: Pick<OrgPlanStatus, "ends_at" | "full_access_until"> | null,
  now = Date.now(),
) {
  const boundaries = [status?.ends_at, status?.full_access_until]
    .filter((at): at is Date => at != null)
    .map((at) => new Date(at).getTime() + BOUNDARY_GRACE_MS - now)
    .filter((untilAsked) => untilAsked > 0);
  return Math.min(PLAN_STATUS_POLL_MS, ...boundaries);
}

const HOUR_MS = 60 * 60_000;
const DAY_MS = 24 * HOUR_MS;

// How long until the app's own watch asks for a plan again, to see it come back;
// a page that shows something of the plan asks more often. One that has
// stopped can be back at any time. One in force is asked just after it can stop,
// and once a day until then, since a timer can't wait for months. A member isn't
// told a last day that is far off, so a plan without one is asked every hour.
// One that runs past its last day by this computer's clock is about to stop.
export function msUntilPlanReturns(
  plan: OrgPlanResponse | undefined,
  now = Date.now(),
) {
  if (!plan || hasStopped(plan)) return PLAN_STATUS_POLL_MS;
  const boundaries = [plan.ends_at, plan.full_access_until]
    .filter((at): at is Date => at != null)
    .map((at) => new Date(at).getTime() + BOUNDARY_GRACE_MS - now);
  if (boundaries.length === 0) return HOUR_MS;
  const ahead = boundaries.filter((untilAsked) => untilAsked > 0);
  if (ahead.length === 0) return PLAN_STATUS_POLL_MS;
  return Math.min(DAY_MS, ...ahead);
}

// Why Run, Schedule and Otto's chat are off while the organization is
// read-only: the same words its banner starts with.
export function readOnlyReason(status: OrgPlanStatus) {
  const ended = status.ends_at ? ` on ${formatPlanDay(status.ends_at)}` : "";
  return `${status.org_name}'s plan ended${ended}. Workflows and chats are read-only until it's renewed.`;
}

// For words alone: in the grace days it has ended too, and everything still
// works. What is switched off goes by `hasStopped`, or `useOrgWork`.
export function hasPlanEnded({ state }: OrgPlanResponse) {
  return state === "ended" || state === "grace";
}

export function hasNoPlan({ state }: OrgPlanResponse) {
  return state === "none" || state === "canceled";
}

export type StoppedPlan = OrgPlanResponse & {
  state: "ended" | "none" | "canceled";
};

// Nothing runs on it any more, not even for a few grace days: the server refuses
// work exactly then.
export function hasStopped(plan: OrgPlanResponse): plan is StoppedPlan {
  return plan.state === "ended" || hasNoPlan(plan);
}

// On a control that is off for it, for a pointer and a screen reader.
export function offReason(plan: StoppedPlan, orgName: string) {
  switch (plan.state) {
    case "ended":
      return `Read-only until ${orgName}'s plan is renewed`;
    case "canceled":
      return `Starts again when ${orgName} has a plan`;
    case "none":
      return `Starts when ${orgName} has a plan`;
  }
}

// Under an item that can't be answered, or over several: what they wait for.
export function waitsUntil(plan: StoppedPlan, orgName: string, count = 1) {
  const what = count === 1 ? "This waits" : "These wait";
  switch (plan.state) {
    case "ended":
      return `${what} until ${orgName}'s plan is renewed.`;
    case "canceled":
      return `${what} until ${orgName} has a plan again.`;
    case "none":
      return `${what} until ${orgName} has a plan.`;
  }
}
