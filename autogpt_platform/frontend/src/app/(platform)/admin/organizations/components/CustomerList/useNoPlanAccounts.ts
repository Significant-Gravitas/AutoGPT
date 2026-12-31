"use client";

import {
  getAdminListOrganizationAccess,
  getGetAdminListOrganizationAccessQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ListedOrgAccessGrant } from "@/app/api/__generated__/models/listedOrgAccessGrant";
import { okData } from "@/app/api/helpers";
import { useQuery } from "@tanstack/react-query";

// The most accounts the server gives in one answer.
const PAGE_SIZE = 200;

/** The accounts with organizations that own none with a plan, and that no
 * setup waits for. Not asked for before staff look. */
export function useNoPlanAccounts(isEnabled: boolean) {
  const query = useQuery({
    queryKey: [...getGetAdminListOrganizationAccessQueryKey(), "no-plan"],
    queryFn: loadAll,
    enabled: isEnabled,
    staleTime: 0,
  });

  return {
    accounts: query.data ?? [],
    isLoading: query.isLoading,
    isError: query.isError,
    count: query.isError ? undefined : query.data?.length,
    retry: () => void query.refetch(),
  };
}

// All of them, for the page to search: the server takes what it searches for
// in the request's address, where a customer's would reach the logs.
async function loadAll({ signal }: { signal: AbortSignal }) {
  const grants = new Map<string, ListedOrgAccessGrant>();
  for (let page = 1; ; page += 1) {
    const answer = okData(
      await getAdminListOrganizationAccess(
        { without_plan: true, page, page_size: PAGE_SIZE },
        { signal },
      ),
    );
    if (!answer) throw new Error("The accounts didn't load");
    answer.grants.forEach((grant) => grants.set(grant.user_id, grant));
    if (answer.grants.length === 0 || page * PAGE_SIZE >= answer.total) break;
  }
  return [...grants.values()];
}
