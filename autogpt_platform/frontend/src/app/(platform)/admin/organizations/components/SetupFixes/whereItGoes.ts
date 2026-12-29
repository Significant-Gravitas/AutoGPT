import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import {
  type CheckedAccount,
  getOwnedWithoutPlan,
} from "../AddressCheck/checkAddress";

/** What a save does for an account that has shown the address is theirs: the
 * server gives the setup at once wherever it can. */
export function describeWhereItGoes(
  setup: PendingCustomerSetup,
  account: CheckedAccount | null | undefined,
) {
  const { organization_name: name } = setup;
  if (setup.organization_id !== null) {
    return `${name ?? "Their organization"} gets its plan now, with everything above.`;
  }
  if (name) return `${name} is created now, with everything above.`;
  if (!account) {
    return "The plan goes on the organization they made, or waits for the one they create.";
  }
  const free = getOwnedWithoutPlan(account);
  if (free.length === 1) {
    return `${free[0].name} gets its plan now, with everything above.`;
  }
  return free.length === 0
    ? "The plan waits for the organization they create."
    : "You are asked which of their organizations it is for.";
}
