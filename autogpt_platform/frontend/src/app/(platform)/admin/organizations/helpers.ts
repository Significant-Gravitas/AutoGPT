import type { OrgAccessStatus } from "@/app/api/__generated__/models/orgAccessStatus";
import type { OwnedOrganizationAccess } from "@/app/api/__generated__/models/ownedOrganizationAccess";

/** Both hold an account's id: its address stays out of the page's own. */
export const ACCOUNT_QUERY_PARAM = "account";
export const SET_UP_QUERY_PARAM = "set-up";

export function getTeamCustomersHref(userID: string) {
  return `/admin/organizations?${new URLSearchParams({ [ACCOUNT_QUERY_PARAM]: userID })}`;
}

/** In place of an id, for an address that no account has. */
export const SOMEBODY_NEW = "new";

export function getSetUpHref(userID: string) {
  return `/admin/organizations?${new URLSearchParams({ [SET_UP_QUERY_PARAM]: userID })}`;
}

export function describeWaitingSetup(status: OrgAccessStatus | undefined) {
  if (!status?.setup_keeps_waiting) return undefined;
  return "A customer setup is still waiting for this address and starts once they verify it. To stop it too, cancel it under Waiting in Team customers.";
}

export function describeOwnedTurnedOn(owned: OwnedOrganizationAccess[]) {
  const names = owned.filter((org) => org.enabled).map((org) => org.org_name);
  if (names.length === 0) return undefined;
  const which =
    names.length === 1
      ? "The team organization they own is"
      : "The team organizations they own are";
  return `${which} on too: ${names.join(", ")}.`;
}
