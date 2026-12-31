import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import type { RefusalCode } from "../../failures";
import {
  type CheckedAccount,
  getOwned,
  getOwnedWithoutPlan,
} from "../AddressCheck/checkAddress";

const NEEDS_A_NAME: (RefusalCode | null)[] = [
  "owns_that_name",
  "owns_one_with_a_plan",
  "owns_one_somebody_else_created",
];

/** Whether another name for the organization is what a refusal asks for. */
export function needsAName(code: RefusalCode | null) {
  return NEEDS_A_NAME.includes(code);
}

/** Why nothing can be moved, now or any more. */
export interface Stop {
  why: string;
  /** The address that shows what came of it. */
  lookUp?: string;
}

export const LAST_DAY_PASSED: Stop = {
  why: "The plan's last day has already passed. Change the last day first, then fix the address.",
};

/** A setup that is gone after moves to *emails* that weren't answered: one of
 * them may have given it at once, or somebody canceled it. */
export function describeGone(
  setup: PendingCustomerSetup,
  emails: string[],
): Stop {
  const what = setup.credits ? "the plan and credits" : "the plan";
  const who = emails.join(" or ");
  return {
    why: `This setup isn't waiting any more. Either the move went through and ${who} has ${what} now, or it was canceled meanwhile. Look ${who} up to see.`,
    lookUp: emails.at(-1),
  };
}

/** What a question says of the setup until it is answered. */
export function describeSoFar(unanswered: string[]) {
  return unanswered.length > 0
    ? `It isn't known yet whether the setup was moved to ${unanswered.join(" or ")}.`
    : "Nothing has moved yet.";
}

export function hasEnded(setup: PendingCustomerSetup) {
  return setup.ends_at !== null && setup.ends_at <= new Date();
}

/** For an account that only the server's question names: neither whether it has
 * proved the address nor what it owns is said there. *hasPlace* when a name or
 * a choice was given here for where it goes. */
export function describeMaybeAtOnce(
  setup: PendingCustomerSetup,
  hasPlace: boolean,
) {
  const isSure = hasPlace || namesNewOne(setup);
  const are = setup.credits ? "are" : "is";
  return [
    `If they have proved this address, ${describeSold(setup)} ${isSure ? are : "may be"} given at once.`,
    setup.credits ? "Credits can't be taken back." : null,
  ]
    .filter(Boolean)
    .join(" ");
}

/** What a move does at once, or null when it isn't known, or the server asks
 * for something first. */
export function describeGivenAtOnce(
  setup: PendingCustomerSetup,
  account: CheckedAccount | null,
  hasPlace: boolean,
) {
  if (!account?.user.emailVerified || account.user.banned) return null;
  const { email } = account.user;
  const place = hasPlace ? "sure" : getPlace(setup, account);
  if (place === "refused") return null;
  if (place === "none") {
    return `${email} has proved this address, and has no organization yet. The setup waits until they create an organization.`;
  }
  // The server keeps some of those that were stopped until staff give them again.
  const isSure =
    place === "sure" &&
    setup.state !== PendingCustomerSetupState.access_revoked;
  const are = setup.credits ? "are" : "is";
  return [
    `${email} has proved this address, so ${describeSold(setup)} ${isSure ? are : "may be"} given at once.`,
    setup.credits ? "Credits can't be taken back." : null,
  ]
    .filter(Boolean)
    .join(" ");
}

function describeSold({ credits }: PendingCustomerSetup) {
  return credits ? "the plan and credits" : "the plan";
}

// The name beside an id is that organization's, and doesn't go along.
function namesNewOne(setup: PendingCustomerSetup) {
  return setup.organization_id === null && !!setup.organization_name;
}

/** Where the server puts it (place_of in customer_setup_destination.py). It
 * takes one of theirs only without a plan, and only if they created it, which
 * isn't said here: that is "unsure". */
function getPlace(setup: PendingCustomerSetup, account: CheckedAccount) {
  const owned = getOwned(account);
  const chosen = owned.find((org) => org.org_id === setup.organization_id);
  if (chosen) return chosen.plan === null ? "unsure" : "refused";
  if (namesNewOne(setup)) {
    const name = toComparable(setup.organization_name);
    const same = owned.filter((org) => toComparable(org.name) === name);
    if (same.length === 0) return "sure";
    return same.some((org) => org.plan === null) ? "unsure" : "refused";
  }
  if (getOwnedWithoutPlan(account).length > 0) return "unsure";
  return owned.length > 0 ? "refused" : "none";
}

function toComparable(name: string | null) {
  return name?.trim().toLowerCase();
}
