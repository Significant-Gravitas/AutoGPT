"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2CheckLocalPcExecutorOauthAppQueryKey,
  getGetV2CheckMcpSignInQueryKey,
  getGetV2ListOauthAppsQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";

// Any change to an app can change the Local PC check (the executor's app is
// one of them) and the MCP check (which reads every app), so the list and
// both checks refresh together.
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
      queryClient.invalidateQueries({
        queryKey: getGetV2CheckMcpSignInQueryKey(),
      }),
    ]);
  }

  return refresh;
}
