"use client";

import {
  getGetV2ListGrantsOnAGraphQueryKey,
  useGetV2ListGrantsOnAGraph,
} from "@/app/api/__generated__/endpoints/grants/grants";
import {
  getGetV1GetAllGraphVersionsQueryKey,
  useGetV1GetAllGraphVersions,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import {
  getGetV2ListWorkspacesQueryKey,
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { GrantListResponse } from "@/app/api/__generated__/models/grantListResponse";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { normalizeTeam } from "@/services/org-team/normalize";
import { useQueryClient } from "@tanstack/react-query";

import { useForgetWhenRefused } from "../../../../hooks/useForgetWhenRefused";
import {
  describeOwner,
  sortForSharing,
  shareView,
  teamsWithoutIt,
} from "../../helpers";

/** What the box shows: who has the workflow, whose it is, and who may still
 *  get it. */
export function useShareBox(orgId: string, graphId: string) {
  const queryClient = useQueryClient();
  const userId = useAuthStore((state) => state.user?.id ?? null);

  const grantsQuery = useGetV2ListGrantsOnAGraph(orgId, graphId, {
    query: {
      select: (res) => res.data as GrantListResponse,
      staleTime: 0,
      retry: false,
    },
  });
  const teamsQuery = useGetV2ListWorkspaces(orgId, undefined, {
    query: { select: (res) => res.data as TeamResponse[] },
  });
  // Asked for in no one team, so it answers for a workflow of any team the
  // person is in. An owner or admin outside its team gets no history.
  const versionsKey = getTeamScopedQueryKey(
    getGetV1GetAllGraphVersionsQueryKey(graphId),
    orgId,
    null,
  );
  const versionsQuery = useGetV1GetAllGraphVersions(graphId, {
    query: {
      queryKey: versionsKey,
      select: (res) => res.data as GraphModel[],
      staleTime: 0,
      retry: false,
    },
    request: getTenantRequestInit(orgId, null),
  });
  const membersQuery = useGetV2ListOrganizationMembers(orgId, {
    query: { select: (res) => res.data as OrgMemberResponse[] },
  });

  // The server lets only the people who may share a workflow see its shares,
  // so a refusal there means this person can't share it either.
  const isNotAllowed = useForgetWhenRefused(grantsQuery);
  // Without the history a workflow's own team would be offered as a new one,
  // so the box waits for it, except from the server's own "no".
  const versionsError: unknown = versionsQuery.error;
  const isHistoryMissing =
    versionsQuery.isError &&
    !versionsQuery.data &&
    !(
      versionsError instanceof ApiError &&
      (versionsError.status === 403 || versionsError.status === 404)
    );
  const isLoading =
    grantsQuery.isLoading || teamsQuery.isLoading || versionsQuery.isLoading;
  const listing = grantsQuery.data;
  const grants = listing?.grants ?? [];
  const teams = (teamsQuery.data ?? []).map(normalizeTeam);
  const versions = versionsQuery.data ?? [];
  const owner = describeOwner({
    versions,
    teams,
    teamToJoin: listing?.team_to_join ?? null,
    members: membersQuery.data ?? [],
    userId,
  });

  function refresh() {
    void queryClient.invalidateQueries({
      queryKey: getGetV2ListGrantsOnAGraphQueryKey(orgId, graphId),
    });
    void queryClient.invalidateQueries({ queryKey: versionsKey });
  }

  function refreshTeams() {
    void queryClient.invalidateQueries({
      queryKey: getGetV2ListWorkspacesQueryKey(orgId),
    });
  }

  async function handleJoined() {
    const [teamsResult] = await Promise.all([
      teamsQuery.refetch(),
      grantsQuery.refetch(),
      versionsQuery.refetch(),
    ]);
    if (teamsResult.data) syncMemberTeams(orgId, teamsResult.data);
  }

  return {
    view: shareView({
      isNotAllowed,
      isLoading,
      isError:
        (!listing && grantsQuery.isError) ||
        (!teamsQuery.data && teamsQuery.isError) ||
        isHistoryMissing,
      listing,
    }),
    grants,
    teams,
    versions,
    owner,
    addableTeams: sortForSharing(
      teamsWithoutIt({ teams, grants, ownTeamId: owner.teamId }),
    ),
    isRetrying:
      grantsQuery.isFetching ||
      teamsQuery.isFetching ||
      versionsQuery.isFetching,
    retry: () => {
      void grantsQuery.refetch();
      void teamsQuery.refetch();
      if (isHistoryMissing) void versionsQuery.refetch();
    },
    refresh,
    refreshTeams,
    handleJoined,
  };
}
