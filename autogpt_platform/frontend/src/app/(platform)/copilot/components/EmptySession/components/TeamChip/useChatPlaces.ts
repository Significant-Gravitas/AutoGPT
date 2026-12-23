import { useOrgTeamStore } from "@/services/org-team/store";
import { getChatPlaces } from "./helpers";

// The places a chat in `organizationID` can start, `teamID`'s selected. Null
// outside a team organization, where there is nothing to say or to pick.
export function useChatPlaces(
  organizationID: string | null,
  teamID: string | null,
) {
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === organizationID && !org.isPersonal),
  );
  const teams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  return organization
    ? getChatPlaces(organization, teams, listedTeamIDs, teamID)
    : null;
}
