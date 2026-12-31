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
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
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
import { useForgetWhenRefused } from "@/services/org-team/useForgetWhenRefused";
import { useQueryClient } from "@tanstack/react-query";

import { describeOwner, isFromMarketplace, shareView } from "../../helpers";
import { currentVersion } from "../../keptVersion";

/** What the box shows: who has the workflow, whose it is, and who may still
 *  get it. */
export function useShareBox(orgId: string, agent: LibraryAgent) {
  const graphId = agent.graph_id;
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
    query: {
      select: (res) => res.data as OrgMemberResponse[],
      retry: false,
    },
  });

  // The server lets only the people who may share a workflow see its shares,
  // so a refusal there means this person can't share it either.
  const grantsError: unknown = grantsQuery.error;
  const isNotFound =
    grantsError instanceof ApiError && grantsError.status === 404;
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
  const members = membersQuery.data ?? [];
  const ownerType =
    currentVersion(versions)?.owner_type ?? agent.owner_type ?? null;
  const owner = describeOwner({
    versions,
    teams,
    teamToJoin: listing?.team_to_join ?? null,
    members,
    userId,
  });

  /** Done once the list of who has it was read again. */
  function refresh() {
    void queryClient.invalidateQueries({ queryKey: versionsKey });
    return queryClient.invalidateQueries({
      queryKey: getGetV2ListGrantsOnAGraphQueryKey(orgId, graphId),
    });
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
      isNotFound,
      isMarketplaces: isFromMarketplace(agent),
      isEveryones: ownerType === OwnerType.ORG,
      isLoading,
      isError:
        (!listing && grantsQuery.isError) ||
        (!teamsQuery.data && teamsQuery.isError) ||
        isHistoryMissing,
      listing,
    }),
    grants,
    teams,
    mayShare: listing?.may_share ?? false,
    // An older list can name somebody who has left or lost their role.
    members: membersQuery.isError ? null : (membersQuery.data ?? null),
    isLoadingMembers: membersQuery.isLoading,
    versions,
    owner,
    ownerType,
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
