import type { ListedOrgPlan } from "@/app/api/__generated__/models/listedOrgPlan";
import { ListedOrgPlanState } from "@/app/api/__generated__/models/listedOrgPlanState";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { getPlanName, pluralize } from "../../../users/helpers";
import { countDaysPast, getLastDay } from "../../dates";
import { isCanceled } from "../../plan";
import { normalizeAddress } from "../AddressCheck/checkAddress";
import { getRenewedEnd } from "../PlanDialogs/helpers";

/** How long before its last day the server lists a plan as ending
 * (LISTED_AS_ENDING_DAYS in org_plan_list.py). */
const ENDING_DAYS = 30;

/** An organization as a row of the list. */
export interface Customer {
  id: string;
  name: string;
  ownerEmail: string | null;
  tier: string | null;
  seats: number;
  seatsInUse: number;
  endsAt: Date | null;
  worksUntil: Date | null;
  state: ListedOrgPlanState | "no_plan";
  /** Whose address found it, when that isn't its owner's. */
  member?: string;
}

export type ListRow =
  | { kind: "setup"; setup: PendingCustomerSetup }
  | { kind: "customer"; customer: Customer };

export function fromListed(plan: ListedOrgPlan): Customer {
  return {
    id: plan.org_id,
    name: plan.name,
    ownerEmail: plan.owner_email,
    tier: plan.tier,
    seats: plan.seats,
    seatsInUse: plan.seats_in_use,
    endsAt: plan.ends_at,
    worksUntil: plan.full_access_until ?? null,
    state: plan.state,
  };
}

/** One of the organizations of the account with *address*, which may have no
 * plan. */
export function fromSummary(org: OrgPlanSummary, address: string): Customer {
  const isTheirs = normalizeAddress(org.owner_email ?? "") === address;
  return {
    id: org.org_id,
    name: org.name,
    ownerEmail: org.owner_email,
    tier: org.plan?.tier ?? null,
    seats: org.plan?.seats ?? 0,
    seatsInUse: org.seats_in_use,
    endsAt: org.plan?.ends_at ?? null,
    worksUntil: null,
    state: getState(org),
    member: isTheirs ? undefined : address,
  };
}

/** Whether the server's search for *address* has it: that goes by the owner,
 * over organizations with a plan. */
export function isFoundByOwner(org: OrgPlanSummary, address: string) {
  const owner = normalizeAddress(org.owner_email ?? "");
  return org.plan !== null && owner.includes(address);
}

function getState({ plan }: OrgPlanSummary): Customer["state"] {
  if (!plan) return "no_plan";
  if (isCanceled(plan)) return ListedOrgPlanState.canceled;
  if (!plan.in_effect) return ListedOrgPlanState.ended;
  if (!plan.ends_at) return ListedOrgPlanState.active;
  if (new Date(plan.ends_at) <= new Date()) return ListedOrgPlanState.grace;
  const isEnding = -countDaysPast(plan.ends_at) < ENDING_DAYS;
  return isEnding ? ListedOrgPlanState.ending : ListedOrgPlanState.active;
}

/** "Max, 7 of 8 seats", or null without a plan. */
export function describeSeats({ tier, seats, seatsInUse }: Customer) {
  if (!tier) return null;
  const inUse = seatsInUse.toLocaleString("en-US");
  return `${getPlanName(tier)}, ${inUse} of ${pluralize(seats, "seat")}`;
}

export function describeCustomer({ state, endsAt, worksUntil }: Customer) {
  switch (state) {
    case ListedOrgPlanState.active:
      return "Active";
    case ListedOrgPlanState.ending:
      return endsAt ? `Active, ends ${describeEnding(endsAt)}` : "Active";
    case ListedOrgPlanState.grace:
      return worksUntil
        ? `Ended, works until ${formatShort(worksUntil)}`
        : "Ended, still works";
    case ListedOrgPlanState.ended:
      return "Ended, read-only";
    case ListedOrgPlanState.canceled:
      return "Canceled";
    default:
      return "No plan";
  }
}

function describeEnding(endsAt: Date) {
  const days = -countDaysPast(endsAt);
  if (days <= 0) return "today";
  return days === 1 ? "tomorrow" : `in ${pluralize(days, "day")}`;
}

function formatShort(endsAt: Date) {
  return getLastDay(endsAt).toLocaleDateString("en-US", {
    day: "numeric",
    month: "short",
    timeZone: "UTC",
  });
}

export function canRenew({ state, endsAt }: Customer) {
  if (state === "no_plan") return false;
  return getRenewedEnd({ ends_at: endsAt, status: state }) !== null;
}

/** Both in one order, by the last day. Each is in that order already.
 *
 * While more customers are still to be loaded, a setup that comes after the
 * last of them isn't shown: one of those may come before it. */
export function mergeByLastDay(
  setups: PendingCustomerSetup[],
  customers: Customer[],
  isWhole: boolean,
): ListRow[] {
  const rows: ListRow[] = [];
  let next = 0;
  for (const customer of customers) {
    while (
      next < setups.length &&
      isBefore(setups[next].ends_at, customer.endsAt)
    ) {
      rows.push({ kind: "setup", setup: setups[next] });
      next += 1;
    }
    rows.push({ kind: "customer", customer });
  }
  if (isWhole) rows.push(...toSetupRows(setups.slice(next)));
  return rows;
}

export function toSetupRows(setups: PendingCustomerSetup[]): ListRow[] {
  return setups.map((setup) => ({ kind: "setup", setup }));
}

// One with no last day comes after all of them.
function isBefore(one: Date | null, other: Date | null) {
  if (!one) return false;
  return !other || one <= other;
}
