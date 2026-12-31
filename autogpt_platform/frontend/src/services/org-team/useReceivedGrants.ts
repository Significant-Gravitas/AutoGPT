"use client";

import { useState } from "react";

import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";

import { opensSomething } from "./grants";
import { useForgetWhenRefused } from "./useForgetWhenRefused";

interface Args {
  orgId: string | null;
  isShown: boolean;
}

/** Every workflow somebody shared with a team the person is in, but for
 *  shares that open nothing any more. */
export function useReceivedGrants({ orgId, isShown }: Args) {
  const query = useGetV2ListGrantsSharedWithMyTeams(orgId ?? "", {
    query: {
      enabled: isShown && Boolean(orgId),
      select: (res) => res.data as ReceivedGrantResponse[],
    },
  });
  const isRefused = useForgetWhenRefused(query);
  // Asked again after a failure, a query forgets that it failed. What says so,
  // with its "Try again", stays until there is an answer.
  const [failedOrgId, setFailedOrgId] = useState<string | null>(null);
  const hasFailed = query.isError && !query.data && !isRefused;
  if (hasFailed && failedOrgId !== orgId) setFailedOrgId(orgId);
  if (failedOrgId !== null && (query.data || isRefused)) setFailedOrgId(null);
  const isAskedAgain =
    query.isPending && failedOrgId !== null && failedOrgId === orgId;
  const opening = (query.data ?? []).filter(opensSomething);

  return {
    received: isShown && !isRefused ? opening : [],
    /** While the first request runs. Not while a failed one is repeated,
     *  by itself or by "Try again", which can take a while. */
    isFirstAsked: query.isLoading && query.failureCount === 0 && !isAskedAgain,
    couldNotLoad: isShown && (hasFailed || isAskedAgain),
    isRetrying: query.isFetching,
    retry: () => void query.refetch(),
  };
}
