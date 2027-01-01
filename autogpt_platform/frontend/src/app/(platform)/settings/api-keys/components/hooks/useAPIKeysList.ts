"use client";

import {
  getGetV1ListUserApiKeysQueryKey,
  useGetV1ListUserApiKeys,
} from "@/app/api/__generated__/endpoints/api-keys/api-keys";
import { APIKeyStatus } from "@/app/api/__generated__/models/aPIKeyStatus";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";

export const API_KEYS_QUERY_KEY = getGetV1ListUserApiKeysQueryKey();

export function useAPIKeysList() {
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const activeTeamID = useOrgTeamStore((s) => s.activeTeamID);
  // The query's key names the organization and the team, so the list waits
  // until they are known: a new key loads it again and rebuilds its rows, each
  // with the dialogs it holds.
  const isReady = useOrgTeamStore(isWorkspaceOpen);
  const query = useGetV1ListUserApiKeys({
    request: getTenantRequestInit(activeOrgID, activeTeamID, isReady),
    query: {
      enabled: isReady,
      queryKey: getTeamScopedQueryKey(
        API_KEYS_QUERY_KEY,
        activeOrgID,
        activeTeamID,
      ),
      select: (response) =>
        response.status === 200
          ? response.data.filter((key) => key.status === APIKeyStatus.ACTIVE)
          : [],
    },
  });

  const keys = query.data ?? [];
  const isLoading = query.isLoading || !isReady;

  return {
    keys,
    isLoading,
    isError: query.isError,
    error: query.error,
    refetch: query.refetch,
    isEmpty: !isLoading && !query.isError && keys.length === 0,
  };
}
