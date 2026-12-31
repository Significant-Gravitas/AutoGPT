"use client";

import {
  getAdminListWaitingCustomerSetups,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { useQuery } from "@tanstack/react-query";
import { loadWhole } from "../../loadWhole";

// The most setups the server gives in one answer.
const PAGE_SIZE = 50;

/** Every waiting setup, as the server can't search or sort them. */
export function useWaitingSetups() {
  const query = useQuery({
    queryKey: [...getGetAdminListWaitingCustomerSetupsQueryKey(), "all"],
    queryFn: async ({ signal }) => (await loadWaitingSetups(signal)).setups,
    staleTime: 0,
  });

  return {
    setups: query.data,
    /** When these came, 0 before the first. */
    loadedAt: query.dataUpdatedAt,
    isLoading: query.isLoading,
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}

/** The waiting setups as they are now, and whether that is every one of them. */
export async function loadWaitingSetups(signal?: AbortSignal) {
  const { rows, isWhole } = await loadWhole({
    pageSize: PAGE_SIZE,
    getID: (setup: PendingCustomerSetup) => setup.id,
    loadPage: async (page) => {
      const answer = okData(
        await getAdminListWaitingCustomerSetups(
          { page, page_size: PAGE_SIZE },
          { signal },
        ),
      );
      if (!answer) throw new Error("The waiting setups didn't load");
      return { rows: answer.setups, total: answer.total };
    },
  });
  return { setups: rows, isWhole };
}
