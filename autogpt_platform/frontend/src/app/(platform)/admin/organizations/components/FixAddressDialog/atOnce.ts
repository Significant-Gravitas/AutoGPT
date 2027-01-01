import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import { normalizeAddress } from "../AddressCheck/checkAddress";
import { type Buyer, getTiming } from "../AddressCheck/timing";
import { hasEnded } from "./helpers";

/** Nobody has these yet, or they stay stopped for whoever does. */
const NEEDS_PROOF: PendingCustomerSetupState[] = [
  PendingCustomerSetupState.no_account,
  PendingCustomerSetupState.email_not_verified,
  PendingCustomerSetupState.access_revoked,
];

interface Move {
  setup: PendingCustomerSetup;
  /** Where it moves to, normalized. */
  email: string;
  buyer: Buyer;
  /** A name or one of theirs was given here for where it goes. */
  hasPlace: boolean;
}

/** What a move can give at once, or null when that is nothing. Every case is
 * in fix-address-at-once.test.tsx. */
export function describeAtOnce({ setup, email, buyer, hasPlace }: Move) {
  const isThere = normalizeAddress(setup.email) === email;
  if (!setup.tier || hasEnded(setup) || isThere) return null;
  // The name beside an id is that organization's, and doesn't go along.
  const isNamed = !setup.organization_id && !!setup.organization_name;

  switch (getTiming(buyer, hasPlace || isNamed)) {
    case "asked":
      return `If they have proved this address, ${describeMay(setup)}`;
    case "not-proved":
      // Whoever had it before keeps it, also with an address not proved yet.
      return NEEDS_PROOF.includes(setup.state)
        ? null
        : `If this setup was theirs already, ${describeMay(setup)}`;
    case "waits-for-theirs":
      return [
        `${email} has proved this address, but owns no organization yet. The setup waits until they create one.`,
        setup.state === PendingCustomerSetupState.access_revoked
          ? "It was stopped, so you may have to give it again too."
          : null,
      ]
        .filter(Boolean)
        .join(" ");
    case "needs-a-name":
    case "may-be-now":
      return `${email} has proved this address, so ${describeMay(setup)}`;
    default:
      return null;
  }
}

function describeMay({ credits }: PendingCustomerSetup) {
  return credits
    ? "the plan and credits may be given at once. Credits can't be taken back."
    : "the plan may be given at once.";
}
