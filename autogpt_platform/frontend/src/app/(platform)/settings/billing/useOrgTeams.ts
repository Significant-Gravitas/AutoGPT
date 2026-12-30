import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

// The spend row says so itself for a billing manager, who isn't told of a
// private team they aren't in. A server from before that leaves it out.
type MarkedTeam = TeamSpend & { is_private?: boolean };

// The organization's teams the viewer may know of.
export function useOrgTeams() {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const { data } = useGetV2ListWorkspaces(organizationID ?? "", undefined, {
    request: getTenantRequestInit(organizationID, null),
    query: {
      enabled: Boolean(organizationID),
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  const teams = data ?? [];

  function describeTeam(spend: MarkedTeam) {
    const team = teams.find(({ id }) => id === spend.team_id);
    return {
      isGeneral: team?.is_default ?? false,
      isPrivate: team?.join_policy === "PRIVATE" || spend.is_private === true,
    };
  }

  return { teams, describeTeam };
}
