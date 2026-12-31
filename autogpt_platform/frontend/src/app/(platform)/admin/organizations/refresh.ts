import {
  getGetAdminListAnAccountSTeamOrganizationsQueryKey,
  getGetAdminListOrganizationAccessQueryKey,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { QueryClient } from "@tanstack/react-query";

/** Loads again what the page shows of organizations and their plans. */
export function refreshOrganizations(queryClient: QueryClient) {
  const [path] = getGetAdminListAnAccountSTeamOrganizationsQueryKey();
  // An account's organizations, and each organization by its id.
  void queryClient.invalidateQueries({
    predicate: ({ queryKey }) => String(queryKey[0]).startsWith(path),
  });
}

/** Loads again everything that a setup can change. */
export function refreshSetups(queryClient: QueryClient) {
  for (const [path] of [
    getGetAdminListWaitingCustomerSetupsQueryKey(),
    getGetAdminListOrganizationAccessQueryKey(),
  ]) {
    void queryClient.invalidateQueries({ queryKey: [path] });
  }
  refreshOrganizations(queryClient);
}
