import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import {
  type CheckedAccount,
  getOwned,
  getOwnedWithoutPlan,
} from "../AddressCheck/checkAddress";
import { BLOCKED, getTiming } from "../AddressCheck/timing";

/** What saving a waiting setup again does. *account* is who has its address,
 * null when nobody does, and undefined when that isn't known. */
export function describeSavedAgain(
  setup: PendingCustomerSetup,
  account: CheckedAccount | null | undefined,
) {
  if (account === undefined) {
    return "If they have signed up and verified their address, it may be given at once. Otherwise it goes back to waiting.";
  }
  const { organization_name: name, organization_id: id } = setup;
  const what = name ?? "the plan";
  // Whoever had it before can have changed their address since.
  if (!account) {
    return `It goes back to waiting: ${what} starts when they sign up and verify this address. If somebody had it already, it may be given at once.`;
  }
  switch (getTiming(account, id !== null || !!name)) {
    case "banned":
      return BLOCKED.banned;
    case "closed":
      return BLOCKED.closed;
    case "not-proved":
      return `It goes back to waiting: ${what} starts when they verify this address. If they had it already, it may be given at once.`;
    // Saved as it is, it isn't refused for want of a name.
    case "needs-a-name":
    case "waits-for-theirs":
      return "The plan waits for the organization they create.";
    default:
      return describeWhere(setup, account);
  }
}

function describeWhere(setup: PendingCustomerSetup, account: CheckedAccount) {
  const { organization_name: name, organization_id: id } = setup;
  if (id !== null) {
    return `${name ?? "Their organization"} may get its plan at once, with everything above.`;
  }
  if (name) {
    return ownsOneCalled(account, name)
      ? `They have an organization called ${name} already, so this may need another name next.`
      : `${name} may be created at once, with everything above.`;
  }
  const free = getOwnedWithoutPlan(account);
  return free.length === 1
    ? `${free[0].name} may get its plan at once, with everything above.`
    : "You may be asked which of their organizations it is for.";
}

// As the server compares names.
function ownsOneCalled(account: CheckedAccount, name: string) {
  const wanted = name.trim().toLowerCase();
  return getOwned(account).some(
    (org) => org.name.trim().toLowerCase() === wanted,
  );
}
