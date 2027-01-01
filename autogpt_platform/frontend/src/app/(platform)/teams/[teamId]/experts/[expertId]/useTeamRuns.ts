import {
  getListTeamExpertRunsQueryKey,
  getReadTeamExpertRunQueryKey,
  listTeamExpertRuns,
  readTeamExpertRun,
  useCountTeamExpertRuns,
  useGetTeamExpertRun,
  useListTeamExpertRuns,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertRun } from "@/app/api/__generated__/models/teamExpertRun";
import type { TeamExpertRunCount } from "@/app/api/__generated__/models/teamExpertRunCount";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { retryUnless } from "@/lib/react-query/retry-unless";
import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query";

// Whatever draws what these read stands inside `RoutineRunMedia`.

export type Run = TeamExpertRun;
export type RunCount = TeamExpertRunCount;

const PAGE = 20;
const MESSAGES_PAGE = 50;
const LATEST = 3;

/** Null when none of them can be read, though there are older ones. */
function readableOf(response: Awaited<ReturnType<typeof listTeamExpertRuns>>) {
  const list = okData(response);
  return list?.has_more && list.runs.length === 0 ? null : list?.runs;
}

type Expert = Pick<TeamExpert, "id" | "organization_id" | "team_id">;

function placeOf({ organization_id, team_id, id }: Expert) {
  return [organization_id, team_id, id] as const;
}

/** An expert's runs, newest first, those of one routine if given. */
export function useRuns(expert: Expert, routineID: string | null) {
  // A null would go out as the text "null", so what isn't asked for is left out.
  const params = { routine_id: routineID ?? undefined, limit: PAGE };
  const query = useInfiniteQuery({
    queryKey: [
      ...getListTeamExpertRunsQueryKey(...placeOf(expert), params),
      "pages",
    ],
    queryFn: ({ pageParam }) =>
      listTeamExpertRuns(
        ...placeOf(expert),
        { ...params, before: pageParam ?? undefined },
        getTenantRequestInit(expert.organization_id, null),
      ),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => okData(page)?.next_before ?? null,
  });
  return {
    runs: query.data?.pages.flatMap((page) => okData(page)?.runs ?? []) ?? null,
    isError: query.isError,
    retry: () => void query.refetch(),
    hasOlder: query.hasNextPage,
    isLoadingOlder: query.isFetchingNextPage,
    isOlderError: query.isFetchNextPageError,
    showOlder: () => void query.fetchNextPage(),
  };
}

// The server says no more than that it has none such.
function isGone(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}

/** One run, by the id that an address names. */
export function useRun(expert: Expert, runID: string, enabled: boolean) {
  // It becomes a part of the request's own address, so nothing else may.
  const isID = /^[\w-]+$/.test(runID);
  const query = useGetTeamExpertRun(...placeOf(expert), runID, {
    query: {
      enabled: enabled && isID,
      select: okData,
      retry: retryUnless(useQueryClient(), isGone),
    },
    request: getTenantRequestInit(expert.organization_id, null),
  });
  return {
    run: query.data ?? null,
    isGone: !isID || isGone(query.error),
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}

/** How many there were since then, and how many of them didn't run. */
export function useRunCount(expert: Expert, since: Date, enabled: boolean) {
  return useCountTeamExpertRuns(
    ...placeOf(expert),
    { since },
    {
      query: { enabled, select: okData },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
}

/** The latest few, for the Overview. */
export function useLatestRuns(expert: Expert) {
  const query = useListTeamExpertRuns(
    ...placeOf(expert),
    { limit: LATEST },
    {
      query: { select: readableOf },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
  return {
    runs: query.data ?? null,
    isError: query.isError || query.data === null,
  };
}

/** The last time one routine ran. */
export function useLastRun(expert: Expert, routineID: string) {
  return useListTeamExpertRuns(
    ...placeOf(expert),
    { routine_id: routineID, limit: 1 },
    {
      query: { select: readableOf },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
}

/** What was said and done in one run, oldest first. */
export function useRunMessages(
  expert: Expert,
  sessionID: string,
  isOver: boolean,
) {
  const query = useInfiniteQuery({
    queryKey: [
      ...getReadTeamExpertRunQueryKey(...placeOf(expert), sessionID),
      "pages",
      // What was read while it went on isn't all of it.
      isOver,
    ],
    staleTime: isOver ? Infinity : undefined,
    queryFn: ({ pageParam }) =>
      readTeamExpertRun(
        ...placeOf(expert),
        sessionID,
        { limit: MESSAGES_PAGE, before_sequence: pageParam ?? undefined },
        getTenantRequestInit(expert.organization_id, null),
      ),
    initialPageParam: null as number | null,
    getNextPageParam: (page) => {
      const data = okData(page);
      return data?.has_more ? data.oldest_sequence : null;
    },
  });
  return {
    // Each further page is an earlier one.
    messages:
      query.data?.pages
        .toReversed()
        .flatMap((page) => okData(page)?.messages ?? []) ?? null,
    isError: query.isError,
    retry: () => void query.refetch(),
    hasEarlier: query.hasNextPage,
    isLoadingEarlier: query.isFetchingNextPage,
    isEarlierError: query.isFetchNextPageError,
    showEarlier: () => void query.fetchNextPage(),
  };
}
