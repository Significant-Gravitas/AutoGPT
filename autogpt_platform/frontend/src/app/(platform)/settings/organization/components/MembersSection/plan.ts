import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

// Billing's email to AutoGPT, already written.
export const ASK_FOR_SEATS_URL = "/settings/billing?email=seats";
export const ASK_ABOUT_PLAN_URL = "/settings/billing?email=time";
export const ASK_TO_DELETE_URL = "/settings/billing?email=delete";

export function isPlanStopped(plan: OrgPlanResponse | undefined) {
  return plan?.state === "ended" || plan?.state === "canceled";
}

// Not while the plan isn't known: payments may be off.
export function hasBilling(plan: OrgPlanResponse | undefined) {
  return plan !== undefined && plan.state !== "not_required";
}

// Null where seats aren't counted (payments off), or the viewer isn't told.
export function seatCount(plan: OrgPlanResponse | undefined) {
  if (plan?.seats == null || plan.seats_in_use == null) return null;
  return {
    total: plan.seats,
    taken: plan.seats_in_use,
    free: Math.max(0, plan.seats - plan.seats_in_use),
  };
}

// The server refuses an invitation without a free seat, and without a plan
// that counts. While the plan isn't known, it is left to the server.
export function canTakeInvitations(plan: OrgPlanResponse | undefined) {
  if (plan?.state === "none" || isPlanStopped(plan)) return false;
  return seatCount(plan)?.free !== 0;
}

// Pending invitations hold a seat each, so what the members don't take is
// theirs: how many are invited, for a viewer who can't list them.
export function invitedFromSeats(
  plan: OrgPlanResponse | undefined,
  memberCount: number,
) {
  return Math.max(0, (seatCount(plan)?.taken ?? memberCount) - memberCount);
}
