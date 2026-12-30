import { useListTeamExperts } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

interface Args {
  orgID: string;
  teamID: string;
}

/** A team's experts, and what the person may do with them: buttons follow
 *  `permissions`, never roles. `managers` are the team's admins, for somebody
 *  who may not manage them. */
export function useTeamExperts({ orgID, teamID }: Args) {
  const { data, isLoading, isError, refetch } = useListTeamExperts(
    orgID,
    teamID,
    {
      request: getTenantRequestInit(orgID, null),
      query: { select: okData },
    },
  );
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, teamID, {
    query: {
      select: okData,
      enabled: data?.permissions.can_manage === false,
    },
  });

  return {
    experts: data?.experts ?? [],
    permissions: data?.permissions,
    managers: (members ?? []).filter((member) => member.is_admin),
    isLoading,
    isError,
    refetch,
  };
}
