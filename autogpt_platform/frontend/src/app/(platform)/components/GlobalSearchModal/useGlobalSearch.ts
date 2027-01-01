import { startsWhen } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  getGetSearchGlobalSearchQueryKey,
  useGetSearchGlobalSearch,
} from "@/app/api/__generated__/endpoints/search/search";
import { useIsBillingEnabled } from "@/hooks/useIsBillingEnabled";
import type { GlobalSearchResponse } from "@/app/api/__generated__/models/globalSearchResponse";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";
import { buildActionsBucket } from "./actions";
import { buildBucketsFromResponse } from "./helpers";
import { buildNavigationBucket } from "./navigation";

const DEBOUNCE_MS = 200;
const PER_TYPE_LIMIT = 4;
const WHAT_STARTS = "Search in your chats, workflows and files starts";

export function useGlobalSearch(isOpen: boolean) {
  const pathname = usePathname();
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const activeTeamID = useOrgTeamStore((s) => s.activeTeamID);
  const isBillingEnabled = useIsBillingEnabled();
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");

  useEffect(() => {
    if (!isOpen) {
      setQuery("");
      setDebouncedQuery("");
    }
  }, [isOpen]);

  useEffect(() => {
    const timeout = window.setTimeout(() => {
      setDebouncedQuery(query);
    }, DEBOUNCE_MS);
    return () => window.clearTimeout(timeout);
  }, [query]);

  // Once a word is typed the server refuses the search while the plan has
  // stopped. The recent items, and what is filtered here, need no plan.
  const { stoppedPlan, orgName, isLoading } = useOrgWork();
  const isSearchOff = stoppedPlan !== null && query.trim() !== "";

  const params = {
    q: debouncedQuery.trim(),
    per_type_limit: PER_TYPE_LIMIT,
  };
  const isPlanComing = activeOrgID !== null && isLoading && params.q !== "";
  const { data, isFetching, isError } = useGetSearchGlobalSearch(params, {
    request: getTenantRequestInit(activeOrgID, activeTeamID),
    query: {
      queryKey: getTeamScopedQueryKey(
        getGetSearchGlobalSearchQueryKey(params),
        activeOrgID,
        activeTeamID,
      ),
      enabled:
        isOpen && !isPlanComing && (stoppedPlan === null || params.q === ""),
      // Keep the previous bucket of results visible while a new
      // query is in-flight so the modal doesn't flash empty on every
      // keystroke.
      placeholderData: (prev) => prev,
      // Recent-items (empty query) responses are cached server-side
      // but a short client cache cuts the request on quick re-opens.
      staleTime: 10_000,
    },
  });

  const response =
    data?.status === 200 && !isSearchOff
      ? (data.data as GlobalSearchResponse)
      : undefined;

  // First fetch after opening: no results have landed yet (``placeholderData``
  // keeps the previous response on every later fetch, so ``response`` is only
  // undefined here). Suppress the instant command buckets too while this is
  // true — otherwise navigation/actions render immediately, the modal looks
  // "done", and the async results pop in a second later and shove everything
  // down. Returning no buckets lets the modal show its loading skeleton, then
  // results + commands appear together with no re-layout.
  const isSearching = (isFetching || isPlanComing) && !isSearchOff;
  const isInitialLoading = isSearching && !response;

  const { buckets: searchBuckets, itemsById } =
    buildBucketsFromResponse(response);

  // Client-side command buckets (navigation + actions) filtered against
  // the live query (no debounce — local match is instant). On an exact
  // name match ("Builder", "Copy user ID") the bucket is hoisted above
  // the search results; otherwise it trails them so search stays the
  // primary intent. Priority order on exact match: navigation, actions.
  const commandBuckets = [
    buildNavigationBucket(query, pathname, isBillingEnabled),
    buildActionsBucket(query),
  ];
  const topBuckets = commandBuckets.flatMap((entry) =>
    entry.bucket && entry.isExactMatch ? [entry.bucket] : [],
  );
  const bottomBuckets = commandBuckets.flatMap((entry) =>
    entry.bucket && !entry.isExactMatch ? [entry.bucket] : [],
  );

  const buckets = isInitialLoading
    ? []
    : [...topBuckets, ...searchBuckets, ...bottomBuckets];

  return {
    query,
    setQuery,
    buckets,
    itemsById,
    isFetching: isSearching,
    isError: isError && !isSearchOff,
    offNote: isSearchOff
      ? `${startsWhen(WHAT_STARTS, stoppedPlan, orgName)}.`
      : null,
  };
}
