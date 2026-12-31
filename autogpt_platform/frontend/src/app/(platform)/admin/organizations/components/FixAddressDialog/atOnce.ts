import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { PendingCustomerSetupState } from "@/app/api/__generated__/models/pendingCustomerSetupState";
import {
  type CheckedAccount,
  getOwned,
  normalizeAddress,
} from "../AddressCheck/checkAddress";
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
  /** Whom the check found there, or "asked" for an account that only the
   * server's question names, which says nothing of where it stands. */
  account: CheckedAccount | "asked" | null;
  /** A name or one of theirs was given here for where it goes. */
  hasPlace: boolean;
}

/** What a move can give at once, or null when that is nothing. It is never
 * more than "may": who created an organization, whether it is archived and
 * whether a stop stays decide it on the server, and aren't said here. Every
 * case is in fix-address-at-once.test.tsx. */
export function describeAtOnce({ setup, email, account, hasPlace }: Move) {
  const isThere = normalizeAddress(setup.email) === email;
  if (!account || !setup.tier || hasEnded(setup) || isThere) return null;
  if (account === "asked") {
    return `If they have proved this address, ${describeMay(setup)}`;
  }
  const { user } = account;
  if (user.banned) return null;
  if (user.isClosed) {
    return `The owner of ${email} asked to delete that account, so nothing is given while it is closed.`;
  }
  if (!user.emailVerified) {
    // Whoever had it before keeps it, also with an address not proved yet.
    return NEEDS_PROOF.includes(setup.state)
      ? null
      : `If this setup was theirs already, ${describeMay(setup)}`;
  }
  // The name beside an id is that organization's, and doesn't go along.
  const isNamed = !setup.organization_id && !!setup.organization_name;
  if (!hasPlace && !isNamed && getOwned(account).length === 0) {
    const waits = `${email} has proved this address, but owns no organization yet. The setup waits until they create one.`;
    return setup.state === PendingCustomerSetupState.access_revoked
      ? `${waits} It was stopped, so you may have to give it again too.`
      : waits;
  }
  return `${email} has proved this address, so ${describeMay(setup)}`;
}

function describeMay({ credits }: PendingCustomerSetup) {
  return credits
    ? "the plan and credits may be given at once. Credits can't be taken back."
    : "the plan may be given at once.";
}
