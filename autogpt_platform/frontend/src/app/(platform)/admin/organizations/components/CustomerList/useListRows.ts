"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { getSetupName } from "../CustomerSetups/states";
import { type ListRow, mergeByLastDay, toSetupRows } from "./customers";
import { matchesSearch, putFirst, sortSetups, type TabID } from "./helpers";
import { useCustomers } from "./useCustomers";

const SEARCH_DEBOUNCE_MS = 300;

interface Args {
  /** Undefined until they load. */
  setups: PendingCustomerSetup[] | undefined;
  tab: TabID;
  search: string;
  limit: number;
  /** The one just saved: first while its receipt is open. */
  newSetupID?: string;
}

/** The rows of the open tab, but for "No plan", and how many each tab has. */
export function useListRows({ setups, tab, search, limit, newSetupID }: Args) {
  const typed = search.trim();
  // For the setups too, so that they never stand beside another search's rows.
  const sought = useDebouncedValue(typed, SEARCH_DEBOUNCE_MS);
  const customers = useCustomers({
    tab,
    search: sought,
    isTyping: typed !== sought,
  });
  const sorted = sortSetups(setups ?? []);
  const { counts } = customers;

  function find(all: PendingCustomerSetup[]) {
    const found = all.filter((setup) =>
      matchesSearch(sought, getSetupName(setup), setup.email),
    );
    return putFirst(found, newSetupID);
  }

  function getRows(): { rows: ListRow[]; total: number } {
    const organizations = customers.customers.map((customer): ListRow => ({
      kind: "customer",
      customer,
    }));
    switch (tab) {
      case "needs-you":
        return countAll(toSetupRows(find(sorted.stuck)));
      case "waiting":
        return countAll(toSetupRows(find(sorted.waiting)));
      case "all": {
        const stuck = find(sorted.stuck);
        const waiting = find(sorted.waitingByLastDay);
        return {
          rows: [
            ...toSetupRows(stuck),
            ...mergeByLastDay(waiting, customers.customers, customers.isWhole),
            ...customers.others.map((customer): ListRow => ({
              kind: "customer",
              customer,
            })),
          ],
          total: stuck.length + waiting.length + customers.total,
        };
      }
      default:
        return { rows: organizations, total: customers.total };
    }
  }

  const { rows, total } = getRows();
  const shown = rows.slice(0, limit);

  return {
    rows: shown,
    /** How many more there are, loaded or not. */
    hidden: (customers.isWhole ? rows.length : total) - shown.length,
    customers,
    counts: {
      all: setups && counts ? setups.length + counts.all : undefined,
      "needs-you": setups && sorted.stuck.length,
      waiting: setups && sorted.waiting.length,
      "ending-soon": counts?.["ending-soon"],
      ended: counts?.ended,
    },
    /** For the rows up to *next*, which may not be loaded yet. */
    loadUpTo: (next: number) => {
      if (customers.customers.length < next) customers.loadMore();
    },
  };
}

function countAll(rows: ListRow[]) {
  return { rows, total: rows.length };
}
