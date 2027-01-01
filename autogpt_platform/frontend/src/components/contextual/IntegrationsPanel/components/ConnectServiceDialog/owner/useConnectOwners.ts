import { useTeamRights } from "@/app/(platform)/teams/useTeamRights";
import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

/** Whom the person may connect for, besides themselves: the teams they are in
 *  and may connect for, and the organization for its owner and admins. Asks
 *  nothing for "", where no organization is open. */
export function useConnectOwners(orgID: string) {
  const rights = useTeamRights(orgID);
  const { isOrgAdmin, canChange } = rights;
  const org = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === orgID),
  );
  const { data: teams, isLoading } = useGetV2ListWorkspaces(orgID, undefined, {
    query: { select: okData, enabled: orgID !== "" },
  });

  // General is everybody: what is for all of them is the organization's.
  const own = (teams ?? []).filter(
    (team) => team.is_member && !team.is_default,
  );

  return {
    // Whom they may connect for isn't known before both are.
    isLoading: isLoading || rights.isLoading,
    teams: own.filter(canChange),
    /** The ones somebody else connects for. */
    others: own.filter((team) => !canChange(team)),
    org: isOrgAdmin && org ? org : null,
    orgName: org?.name ?? "",
  };
}
