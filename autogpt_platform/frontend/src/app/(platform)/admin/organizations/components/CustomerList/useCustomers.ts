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
import { describeRefusal, isRefusal } from "../../failures";
import { checkAddress, normalizeAddress } from "../AddressCheck/checkAddress";
import { fromListed, fromSummary, isFoundByOwner } from "./customers";
import { ROWS_AT_A_TIME, type TabID } from "./helpers";

const PATH = getPostAdminListTeamOrganizationsWithAPlanUrl();
const ADDRESS = /^\S+@\S+\.\S{2,}$/;
// "mia@acme.co" may still become "mia@acme.com".
const ADDRESS_SETTLES_MS = 700;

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
  /** What is typed isn't searched for yet. */
  isTyping: boolean;
}

/** The organizations that have a plan, as far as they are loaded. */
export function useCustomers({ tab, search: sought, isTyping }: Args) {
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
  const typed =
    tab === "all" && ADDRESS.test(sought) ? normalizeAddress(sought) : null;
  const settled = useDebouncedValue(typed, ADDRESS_SETTLES_MS);
  // Anything else than an address has nothing to wait for.
  const isSettled = typed === null || settled === typed;
  const address = isSettled ? typed : null;
  const accountQuery = useQuery({
    queryKey: [PATH, "of-account", address],
    queryFn: () => findOrganizations(address!),
    enabled: address !== null,
    staleTime: 0,
    retry: (failures, error) => !isRefusal(error) && failures < 3,
  });

  const pages = query.data?.pages ?? [];
  const listed = pages.flatMap((page) => page.plans).map(fromListed);
  // By id: one that was added meanwhile moves the last of a page onto the next.
  const customers = [...new Map(listed.map((one) => [one.id, one])).values()];
  const isLastLoaded = !query.hasNextPage;
  const others = (accountQuery.data ?? [])
    .filter((org) => !customers.some(({ id }) => id === org.org_id))
    // The search has those on a page that is still to come, and counts them.
    .filter((org) => isLastLoaded || !isFoundByOwner(org, address ?? ""))
    .map((org) => fromSummary(org, address ?? ""));
  const totals = new Set(pages.map(({ total }) => total));
  // One that was renewed or left meanwhile moved another onto a page that was
  // loaded before.
  const isIncomplete =
    ask !== undefined &&
    pages.length > 1 &&
    isLastLoaded &&
    (totals.size > 1 || !totals.has(customers.length));
  const lookUpRefusal =
    ask !== undefined ? describeRefusal(accountQuery.error) : null;
  const counts = countsQuery.data;
  const isLoading =
    ask !== undefined &&
    (isTyping || !isSettled || query.isLoading || accountQuery.isLoading);

  return {
    customers,
    others,
    /** How many match, loaded or not. */
    total: (pages.at(-1)?.total ?? 0) + others.length,
    isWhole: !isLoading && isLastLoaded,
    isIncomplete,
    /** The address that was typed, when no account signs in with it. */
    nobody: accountQuery.data === null ? address : null,
    isLoading,
    isLoadingMore: query.isFetchingNextPage,
    // The tabs without customers share what "All" has loaded, failed or not.
    isError:
      ask !== undefined &&
      (query.isError || (accountQuery.isError && !lookUpRefusal)),
    /** Why the server doesn't look the address up. */
    lookUpRefusal,
    didCountsFail: ask !== undefined && countsQuery.isError,
    loadMore: () => {
      if (query.hasNextPage) void query.fetchNextPage();
    },
    retry: () => {
      if (query.isError || isIncomplete) void query.refetch();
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

/** Null when no account signs in with *address*. */
async function findOrganizations(address: string) {
  try {
    return (await checkAddress(address))?.organizations ?? null;
  } catch (error) {
    // Not an address that an account can have, and no word on what to do.
    const isNoAddress = isRefusal(error) && error.status === 422;
    if (isNoAddress && !describeRefusal(error)) return null;
    throw error;
  }
}
