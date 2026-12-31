"use client";

import { hashKey, type QueryKey, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import { ApiError } from "@/lib/autogpt-server-api/helpers";

interface Args {
  queryKey: QueryKey;
  error: unknown;
  data: unknown;
}

/** Whether the server refused the person (403), such as after they left the
 *  organization. A query keeps its last answer when a refresh fails, so this
 *  takes that answer out of the cache too: nothing they may no longer see
 *  comes back when a later refresh fails in another way. */
export function useForgetWhenRefused({ queryKey, error, data }: Args) {
  const queryClient = useQueryClient();
  const queryHash = hashKey(queryKey);
  const isRefused = error instanceof ApiError && error.status === 403;
  const hasOldAnswer = data !== undefined;

  useEffect(() => {
    if (!isRefused || !hasOldAnswer) return;
    queryClient
      .getQueryCache()
      .get(queryHash)
      ?.setState({ data: undefined, dataUpdatedAt: 0 });
  }, [isRefused, hasOldAnswer, queryClient, queryHash]);

  return isRefused;
}
