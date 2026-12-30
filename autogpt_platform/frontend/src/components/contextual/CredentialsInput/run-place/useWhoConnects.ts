import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";

import type { RunPlace } from "./helpers";

/** Who can connect a service for the place a workflow runs in. Null for
 *  somebody who can, or while it isn't known. */
export function useWhoConnects({ orgID, team }: RunPlace) {
  const { userID, isOrgAdmin } = useTeamRights(orgID);
  const { data: teamMembers } = useGetV2ListWorkspaceMembers(
    orgID,
    team?.id ?? "",
    { query: { select: okData, enabled: team !== null } },
  );
  const { data: orgMembers } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const people = team
    ? teamMembers?.filter((member) => member.is_admin)
    : orgMembers?.filter((member) => member.is_owner);
  if (isOrgAdmin || people?.some((person) => person.user_id === userID))
    return null;
  return people ?? null;
}
