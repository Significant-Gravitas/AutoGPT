"use client";

import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";

import { opensSomething } from "../components/SharedWithTeamsSection/helpers";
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
  const opening = (query.data ?? []).filter(opensSomething);

  return {
    received: isShown && !isRefused ? opening : [],
    couldNotLoad: isShown && query.isError && !query.data && !isRefused,
    isRetrying: query.isFetching,
    retry: () => void query.refetch(),
  };
}
