"use client";

import {
  getAdminListOrganizationAccess,
  getGetAdminListOrganizationAccessQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { ListedOrgAccessGrant } from "@/app/api/__generated__/models/listedOrgAccessGrant";
import { okData } from "@/app/api/helpers";
import { useQuery } from "@tanstack/react-query";
import { loadWhole } from "../../loadWhole";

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

  const isWhole = query.data?.isWhole ?? true;

  return {
    accounts: query.data?.rows ?? [],
    isLoading: query.isLoading,
    isError: query.isError,
    /** Accounts kept leaving the list while it was read page by page. */
    isIncomplete: !isWhole,
    count: query.isError || !isWhole ? undefined : query.data?.rows.length,
    retry: () => void query.refetch(),
  };
}

// All of them, for the page to search: the server takes what it searches for
// in the request's address, where a customer's would reach the logs.
function loadAll({ signal }: { signal: AbortSignal }) {
  return loadWhole({
    pageSize: PAGE_SIZE,
    getID: (grant: ListedOrgAccessGrant) => grant.user_id,
    loadPage: async (page) => {
      const answer = okData(
        await getAdminListOrganizationAccess(
          { without_plan: true, page, page_size: PAGE_SIZE },
          { signal },
        ),
      );
      if (!answer) throw new Error("The accounts didn't load");
      return { rows: answer.grants, total: answer.total };
    },
  });
}
