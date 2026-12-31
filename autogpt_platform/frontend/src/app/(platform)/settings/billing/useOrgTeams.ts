import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

import type { TeamMark } from "./org-places";

// The organization's teams the viewer may know of.
export function useOrgTeams() {
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const { data, isFetched, failureCount } = useGetV2ListWorkspaces(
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

  // The spend row says itself that a team is private to a reader who isn't in
  // it, and finds it in no list.
  function describeTeam(spend: TeamSpend & TeamMark) {
    const team = teams.find(({ id }) => id === spend.team_id);
    return {
      isGeneral: team?.is_default ?? false,
      isPrivate:
        team?.join_policy === "PRIVATE" || spend.team_is_private === true,
    };
  }

  return {
    teams,
    // True after the first answer, a failed try included, and through later
    // reads: a card that mounts asks for a failed list again.
    isAnswered: isFetched || failureCount > 0,
    describeTeam,
  };
}
