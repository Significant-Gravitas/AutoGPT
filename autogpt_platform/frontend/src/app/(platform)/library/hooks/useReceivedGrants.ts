"use client";

import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";

import { useForgetWhenRefused } from "./useForgetWhenRefused";

interface Args {
  orgId: string | null;
  isShown: boolean;
}

/** Every workflow somebody shared with a team the person is in. */
export function useReceivedGrants({ orgId, isShown }: Args) {
  const query = useGetV2ListGrantsSharedWithMyTeams(orgId ?? "", {
    query: {
      enabled: isShown && Boolean(orgId),
      select: (res) => res.data as ReceivedGrantResponse[],
    },
  });
  const isRefused = useForgetWhenRefused(query);

  return {
    received: isShown && !isRefused ? (query.data ?? []) : [],
    couldNotLoad: isShown && query.isError && !query.data && !isRefused,
    isRetrying: query.isFetching,
    retry: () => void query.refetch(),
  };
}
