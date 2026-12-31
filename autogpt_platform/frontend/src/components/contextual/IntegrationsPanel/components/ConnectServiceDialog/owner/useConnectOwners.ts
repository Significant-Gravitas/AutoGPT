import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

/** Whom the person may connect for, besides themselves: the teams they are in
 *  and may connect for, and the organization for its owner and admins. */
export function useConnectOwners(orgID: string) {
  const { isOrgAdmin, canChange } = useTeamRights(orgID);
  const org = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === orgID),
  );
  const { data: teams } = useGetV2ListWorkspaces(orgID, undefined, {
    query: { select: okData },
  });

  return {
    // General is everybody: what is for all of them is the organization's.
    teams: (teams ?? []).filter(
      (team) => team.is_member && !team.is_default && canChange(team),
    ),
    org: isOrgAdmin && org ? org : null,
    orgName: org?.name ?? "",
  };
}
