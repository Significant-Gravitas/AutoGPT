import type { OrgPlanInput } from "@/app/api/__generated__/models/orgPlanInput";
import type { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { getPlanName } from "../users/helpers";

export const MAX_SEATS = 100_000;
export const NOTE_MAX_LENGTH = 500;

// The tiers a team plan can give, from small to large; NO_TIER and TRIAL are
// personal states only.
const PLAN_TIERS: SubscriptionTier[] = [
  SubscriptionTier.BASIC,
  SubscriptionTier.PRO,
  SubscriptionTier.MAX,
  SubscriptionTier.BUSINESS,
  SubscriptionTier.ENTERPRISE,
];

export const TIER_OPTIONS = PLAN_TIERS.map((tier) => ({
  value: tier,
  label: getPlanName(tier),
}));

export function toTier(value: string) {
  return PLAN_TIERS.find((tier) => tier === value) ?? "";
}

export function isLargerTier(tier: string, than: string) {
  const order: string[] = PLAN_TIERS;
  return order.indexOf(tier) > order.indexOf(than);
}

export function parseSeats(value: string) {
  if (!/^\d+$/.test(value.trim())) return null;
  const seats = Number(value);
  return seats >= 1 && seats <= MAX_SEATS ? seats : null;
}

export function getSeatsError(value: string) {
  if (!value.trim() || parseSeats(value) !== null) return undefined;
  return `Enter a whole number from 1 to ${MAX_SEATS.toLocaleString("en-US")}.`;
}

/** What a save of a plan sends to leave it as it is, but for *change*. A plan
 * is always saved whole: without its note the server deletes the note, and
 * without its status it makes a canceled plan active. */
export function keepPlan(
  plan: OrgPlanView,
  change: Partial<OrgPlanInput> = {},
): OrgPlanInput {
  return {
    tier: plan.tier,
    seats: plan.seats,
    ends_at: plan.ends_at,
    // The server's own word, also if this page doesn't know it: it refuses one
    // that it doesn't know either.
    status: plan.status as OrgPlanInputStatus,
    note: plan.note,
    ...change,
  };
}

export function isCanceled(plan: Pick<OrgPlanView, "status"> | null) {
  return plan?.status === "canceled";
}
