import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";

import type { RunPlace } from "./helpers";

/** Who can connect a service for the place a workflow runs in. Null for
 *  somebody who can, or while it isn't known. */
export function useWhoConnects({ orgID, team }: RunPlace) {
  const { userID, isOrgAdmin, isLoading, owner } = useTeamRights(orgID);
  const { data: teamMembers } = useGetV2ListWorkspaceMembers(
    orgID,
    team?.id ?? "",
    {
      request: getTenantRequestInit(orgID, null),
      query: { select: okData, enabled: team !== null },
    },
  );
  // An owner or admin of the organization can connect for every team.
  if (isLoading || isOrgAdmin) return null;
  if (!team) return owner && [owner];
  const admins = teamMembers?.filter((member) => member.is_admin);
  if (admins?.some((person) => person.user_id === userID)) return null;
  return admins ?? null;
}
