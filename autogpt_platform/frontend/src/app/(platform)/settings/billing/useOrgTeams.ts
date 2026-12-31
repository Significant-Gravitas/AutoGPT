import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

// The organization's teams the viewer may know of. A billing manager isn't
// told of a private team they aren't in, so its spend shows no padlock.
export function useOrgTeams() {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const { data, isError, refetch } = useGetV2ListWorkspaces(
    organizationID ?? "",
    undefined,
    {
      request: getTenantRequestInit(organizationID, null),
      query: {
        enabled: Boolean(organizationID),
        select: (response) =>
          response.status === 200 ? response.data : undefined,
      },
    },
  );
  const teams = data ?? [];

  function describeTeam(teamID: string | null) {
    const team = teams.find(({ id }) => id === teamID);
    return {
      isGeneral: team?.is_default ?? false,
      isPrivate: team?.join_policy === "PRIVATE",
    };
  }

  return {
    teams,
    describeTeam,
    // Only while there are none to go by.
    retryTeams: isError && !data ? () => void refetch() : undefined,
  };
}
