import {
  getPostAdminListTeamOrganizationsWithAPlanUrl,
  getGetAdminListAnAccountSTeamOrganizationsQueryKey,
  getGetAdminListOrganizationAccessQueryKey,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { QueryClient } from "@tanstack/react-query";

/** Loads again what the page shows of organizations and their plans. */
export function refreshOrganizations(queryClient: QueryClient) {
  // An account's organizations, and each organization by its id.
  refreshUnder(
    queryClient,
    getGetAdminListAnAccountSTeamOrganizationsQueryKey()[0],
  );
  refreshUnder(queryClient, getPostAdminListTeamOrganizationsWithAPlanUrl());
}

/** Loads again who has organizations, and what that switches. */
export function refreshAccess(queryClient: QueryClient) {
  refreshUnder(queryClient, getGetAdminListOrganizationAccessQueryKey()[0]);
  refreshOrganizations(queryClient);
}

/** Loads again everything that a setup can change. */
export function refreshSetups(queryClient: QueryClient) {
  refreshUnder(queryClient, getGetAdminListWaitingCustomerSetupsQueryKey()[0]);
  refreshAccess(queryClient);
}

function refreshUnder(queryClient: QueryClient, path: string) {
  void queryClient.invalidateQueries({
    predicate: ({ queryKey }) => String(queryKey[0]).startsWith(path),
  });
}
