import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { CheckedAccount } from "../AddressCheck/checkAddress";

/** How the server's refusals begin that this dialog has an answer to
 * (customer_setup_move.py, customer_setup_destination.py). */
export const REFUSALS = {
  isThereAlready: /^This setup is for that address already/,
  hasEnded: /^The plan's last day has already passed/,
  needsAName: /^This account (already )?owns /,
  isGone: /^This setup isn't waiting any more/,
};

/** Why nothing can be moved, now or any more. */
export interface Stop {
  why: string;
  /** The address that shows what came of it. */
  lookUp?: string;
}

export const LAST_DAY_PASSED: Stop = {
  why: "The plan's last day has already passed. Change the last day first, then fix the address.",
};

/** A setup that is gone after a move to *email* that wasn't answered: that
 * move may have given it at once, or somebody canceled it. */
export function describeGone(setup: PendingCustomerSetup, email: string): Stop {
  const what = setup.credits ? "the plan and credits" : "the plan";
  return {
    why: `This setup isn't waiting any more. Either the move went through and ${email} has ${what} now, or it was canceled meanwhile. Look ${email} up to see.`,
    lookUp: email,
  };
}

export function hasEnded(setup: PendingCustomerSetup) {
  return setup.ends_at !== null && setup.ends_at <= new Date();
}

/** What a move does at once, or null when the setup waits on. */
export function describeGivenAtOnce(
  setup: PendingCustomerSetup,
  account: CheckedAccount | null,
) {
  if (!account?.user.emailVerified || account.user.banned) return null;
  const proved = `${account.user.email} has proved this address`;
  return setup.credits
    ? `${proved}, so the plan and credits are given at once. Credits can't be taken back.`
    : `${proved}, so the plan is given at once.`;
}
