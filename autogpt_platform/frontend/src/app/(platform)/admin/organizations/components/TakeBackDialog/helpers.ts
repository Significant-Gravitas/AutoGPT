import type { OrgAccessStatus } from "@/app/api/__generated__/models/orgAccessStatus";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { normalizeAddress } from "../AddressCheck/checkAddress";

// What the server notes on access that a customer's setup gave
// (ACCESS_NOTE in org_customer_setup.py).
export const ACCESS_FROM_SETUP = "Set up as a customer";

/** Whether the owner's own access goes too when a setup is taken back.
 *
 * That switch turns off every organization the account owns, and stops a setup
 * that waits for it, so it is used only when the setup gave the access and the
 * account has nothing else. Otherwise *why* says what else it has. */
export function getOwnerAccess(
  status: OrgAccessStatus,
  orgID: string,
  setups: PendingCustomerSetup[] | undefined,
): { goesToo: boolean; why?: string } {
  if (!status.grant) return { goesToo: false };
  const keeps = `${status.email} keeps organizations`;
  if (status.grant.note !== ACCESS_FROM_SETUP) {
    return {
      goesToo: false,
      why: `${keeps}: they had them before this setup.`,
    };
  }
  const others = status.owned_organizations.filter(
    (owned) => owned.org_id !== orgID,
  );
  if (others.length > 0) {
    return {
      goesToo: false,
      why: `${keeps}: they own ${others.map((owned) => owned.org_name).join(", ")} too.`,
    };
  }
  if (!setups) {
    return {
      goesToo: false,
      why: `${keeps}: another setup may be waiting for them, as the list didn't load.`,
    };
  }
  const address = normalizeAddress(status.email);
  if (setups.some((setup) => normalizeAddress(setup.email) === address)) {
    return {
      goesToo: false,
      why: `${keeps}: another setup is waiting for them.`,
    };
  }
  return { goesToo: true };
}
