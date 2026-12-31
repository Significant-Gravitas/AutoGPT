"use client";

import {
  getAdminListWaitingCustomerSetups,
  getGetAdminListWaitingCustomerSetupsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { useQuery } from "@tanstack/react-query";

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
  const loaded = await loadPages(signal);
  // One that left the list meanwhile moved another onto a page read before.
  return loaded.isWhole ? loaded : loadPages(signal);
}

async function loadPages(signal?: AbortSignal) {
  // By id: a setup saved meanwhile moves the last of a page onto the next.
  const setups = new Map<string, PendingCustomerSetup>();
  const totals = new Set<number>();
  for (let page = 1; ; page += 1) {
    const answer = okData(
      await getAdminListWaitingCustomerSetups(
        { page, page_size: PAGE_SIZE },
        { signal },
      ),
    );
    if (!answer) throw new Error("The waiting setups didn't load");
    totals.add(answer.total);
    answer.setups.forEach((setup) => setups.set(setup.id, setup));
    if (answer.setups.length === 0 || page * PAGE_SIZE >= answer.total) {
      return {
        setups: [...setups.values()],
        isWhole: totals.size === 1 && totals.has(setups.size),
      };
    }
  }
}
