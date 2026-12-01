"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2CheckLocalPcExecutorOauthAppQueryKey,
  getGetV2ListOauthAppsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";

// Any change to an app can change the Local PC check (the executor's app is
// one of them), so the list and the check refresh together.
export function useRefreshOAuthApps() {
  const queryClient = useQueryClient();

  function refresh() {
    return Promise.all([
      queryClient.invalidateQueries({
        queryKey: getGetV2ListOauthAppsQueryKey(),
      }),
      queryClient.invalidateQueries({
        queryKey: getGetV2CheckLocalPcExecutorOauthAppQueryKey(),
      }),
    ]);
  }

  return refresh;
}
