import type { OrgAccessStatus } from "@/app/api/__generated__/models/orgAccessStatus";
import type { OwnedOrganizationAccess } from "@/app/api/__generated__/models/ownedOrganizationAccess";

export const PAGE_SIZE = 25;

export const ACCOUNT_QUERY_PARAM = "account";

export function getTeamPlansHref(email: string) {
  return `/admin/organizations?${new URLSearchParams({ [ACCOUNT_QUERY_PARAM]: email })}`;
}

export function formatGrantDate(value: string | Date) {
  return new Date(value).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

export function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong.";
}

export function pageCount(total: number, pageSize: number) {
  return Math.max(1, Math.ceil(total / pageSize));
}

export function describeWaitingSetup(status: OrgAccessStatus | undefined) {
  if (!status?.setup_keeps_waiting) return undefined;
  return "A customer setup is still waiting for this address and starts once they verify it. To stop it too, cancel it under Set up a customer on the Organization access page.";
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
