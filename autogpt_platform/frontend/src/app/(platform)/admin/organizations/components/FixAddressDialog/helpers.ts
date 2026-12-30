import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import type { CheckedAccount } from "../AddressCheck/checkAddress";

/** How the server's refusals begin that this dialog has an answer to
 * (customer_setup_move.py, customer_setup_destination.py). */
export const REFUSALS = {
  isThereAlready: /^This setup is for that address already/,
  hasEnded: /^The plan's last day has already passed/,
  needsAName: /^This account (already )?owns /,
};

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
