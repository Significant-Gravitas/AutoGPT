"use client";

import {
  getListWorkspaceFilesQueryKey,
  useListWorkspaceFiles,
} from "@/app/api/__generated__/endpoints/workspace/workspace";
import { okData } from "@/app/api/helpers";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { isHiddenWorkspaceFile } from "@/lib/workspace-files";

/** Files past this many are not counted one by one. */
export const TEAM_FILE_LIMIT = 100;

interface Args {
  orgID: string;
  teamID: string;
}

/** How many files the person has in one team, as the Files page would list
 *  them. `isMore`: there are at least that many. */
export function useTeamFileCount({ orgID, teamID }: Args) {
  const params = { limit: TEAM_FILE_LIMIT };
  const query = useListWorkspaceFiles(params, {
    query: {
      queryKey: getTeamScopedQueryKey(
        getListWorkspaceFilesQueryKey(params),
        orgID,
        teamID,
      ),
      select: okData,
    },
    request: getTenantRequestInit(orgID, teamID),
  });

  return {
    count: (query.data?.files ?? []).filter(
      (file) => !isHiddenWorkspaceFile(file),
    ).length,
    isMore: query.data?.has_more === true,
    isLoading: query.isLoading,
    isError: query.isError,
    refetch: query.refetch,
  };
}
