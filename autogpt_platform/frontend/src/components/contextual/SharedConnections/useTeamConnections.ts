import { useQueries } from "@tanstack/react-query";

import { getListTeamExpertConnectionsQueryOptions } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV1ListSharedCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

// One request for each expert, so not at every return to the window. Giving,
// connecting and removing have them read at once.
const USES_STALE_MS = 30_000;

interface Args {
  orgID: string;
  teamID: string;
  experts: TeamExpert[];
}

/** What a team has connected and what the organization has, with which of the
 *  team's experts use each. */
export function useTeamConnections({ orgID, teamID, experts }: Args) {
  const request = getTenantRequestInit(orgID, null);
  const { data, isLoading, isError, refetch } = useGetV1ListSharedCredentials(
    { team_id: teamID },
    { request, query: { select: okData } },
  );
  const used = useQueries({
    queries: experts.map((expert) =>
      getListTeamExpertConnectionsQueryOptions(orgID, teamID, expert.id, {
        request,
        query: { select: okData, staleTime: USES_STALE_MS },
      }),
    ),
  });
  const connections = [...(data ?? [])].sort((a, b) =>
    serviceName(a).localeCompare(serviceName(b)),
  );

  /** The names of the experts that use it; null while they are read. */
  function usersOf(connection: SharedCredentialMeta) {
    if (used.some((query) => !query.data && !query.isError)) return null;
    return experts
      .filter((_, index) =>
        used[index].data?.connections.some(({ id }) => id === connection.id),
      )
      .map((expert) => expert.name);
  }

  /** What of all this an expert uses; null while that isn't known. */
  function usedBy(expertID: string) {
    const index = experts.findIndex(({ id }) => id === expertID);
    const list = used[index]?.data?.connections;
    return list && data
      ? connections.filter(({ id }) => list.some((each) => each.id === id))
      : null;
  }

  return {
    ofTeam: connections.filter(({ team_id }) => team_id === teamID),
    ofOrg: connections.filter(({ owner_type }) => owner_type === "ORG"),
    usersOf,
    usedBy,
    /** The names of the experts whose own connections couldn't be read. */
    unknownUsers: experts
      .filter((_, index) => used[index].isError && !used[index].data)
      .map((expert) => expert.name),
    isLoading,
    isError: isError && !data,
    refetch: () => {
      void refetch();
      for (const query of used) if (query.isError) void query.refetch();
    },
    areUsersLoading: used.some((query) => query.isLoading),
    areUsersUnknown: used.some((query) => query.isError && !query.data),
  };
}
