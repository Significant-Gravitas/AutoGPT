"use client";

import {
  getPostAdminListTeamOrganizationsWithAPlanUrl,
  postAdminListTeamOrganizationsWithAPlan,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { ListedOrgPlanState } from "@/app/api/__generated__/models/listedOrgPlanState";
import type { OrgPlanSearch } from "@/app/api/__generated__/models/orgPlanSearch";
import { okData } from "@/app/api/helpers";
import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { isRefusal } from "../../failures";
import { checkAddress, normalizeAddress } from "../AddressCheck/checkAddress";
import { fromListed, fromSummary } from "./customers";
import { ROWS_AT_A_TIME, type TabID } from "./helpers";

const PATH = getPostAdminListTeamOrganizationsWithAPlanUrl();
const SEARCH_DEBOUNCE_MS = 300;
const ADDRESS = /^\S+@\S+\.\S+$/;

/** What each tab asks for; the others hold no customers. */
const ASKS: Partial<Record<TabID, OrgPlanSearch>> = {
  all: {},
  "ending-soon": { states: [ListedOrgPlanState.ending] },
  ended: {
    states: [
      ListedOrgPlanState.ended,
      ListedOrgPlanState.grace,
      ListedOrgPlanState.canceled,
    ],
    latest_first: true,
  },
};

interface Args {
  tab: TabID;
  search: string;
}

/** The organizations that have a plan, as far as they are loaded. */
export function useCustomers({ tab, search }: Args) {
  const typed = search.trim();
  const sought = useDebouncedValue(typed, SEARCH_DEBOUNCE_MS);
  const ask = ASKS[tab];
  // Of all of them, whatever is searched for.
  const countsQuery = useQuery({
    queryKey: [PATH, "counts"],
    queryFn: async () => (await load({ page_size: 1 })).counts,
    staleTime: 0,
  });
  const query = useInfiniteQuery({
    queryKey: [PATH, "rows", { ...ask, name_or_email: sought }],
    queryFn: ({ pageParam }) =>
      load({
        ...ask,
        name_or_email: sought,
        page: pageParam,
        page_size: ROWS_AT_A_TIME,
      }),
    initialPageParam: 1,
    getNextPageParam: ({ page, page_size: size, total }) =>
      page * size < total ? page + 1 : undefined,
    enabled: ask !== undefined,
    staleTime: 0,
  });
  // The search goes by the owner. An address can also be a member's, or its
  // organization can have no plan.
  const address =
    tab === "all" && ADDRESS.test(sought) ? normalizeAddress(sought) : null;
  const accountQuery = useQuery({
    queryKey: [PATH, "of-account", address],
    queryFn: () => findOrganizations(address!),
    enabled: address !== null,
    staleTime: 0,
  });

  const pages = query.data?.pages ?? [];
  const listed = pages.flatMap((page) => page.plans).map(fromListed);
  // By id: one that was added meanwhile moves the last of a page onto the next.
  const customers = [...new Map(listed.map((one) => [one.id, one])).values()];
  const others = (accountQuery.data ?? [])
    .filter((org) => !customers.some(({ id }) => id === org.org_id))
    .map((org) => fromSummary(org, address ?? ""));
  const counts = countsQuery.data;
  const isLoading =
    ask !== undefined &&
    (typed !== sought || query.isLoading || accountQuery.isLoading);

  return {
    customers,
    others,
    /** How many match, loaded or not. */
    total: (pages.at(-1)?.total ?? 0) + others.length,
    isWhole: !isLoading && !query.hasNextPage,
    isLoading,
    isLoadingMore: query.isFetchingNextPage,
    isError: query.isError || accountQuery.isError,
    loadMore: () => {
      if (query.hasNextPage) void query.fetchNextPage();
    },
    retry: () => {
      if (query.isError) void query.refetch();
      if (accountQuery.isError) void accountQuery.refetch();
      if (countsQuery.isError) void countsQuery.refetch();
    },
    counts: counts
      ? {
          all: Object.values(counts).reduce((sum, count) => sum + count, 0),
          "ending-soon": counts.ending ?? 0,
          ended:
            (counts.ended ?? 0) + (counts.grace ?? 0) + (counts.canceled ?? 0),
        }
      : null,
  };
}

async function load(ask: OrgPlanSearch) {
  const answer = okData(await postAdminListTeamOrganizationsWithAPlan(ask));
  if (!answer) throw new Error("The customers didn't load");
  return answer;
}

async function findOrganizations(address: string) {
  try {
    return (await checkAddress(address))?.organizations ?? [];
  } catch (error) {
    // Not an address that an account can have.
    if (isRefusal(error) && error.status === 422) return [];
    throw error;
  }
}
