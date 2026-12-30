import { useOrgTeamStore } from "@/services/org-team/store";
import { sortTeams } from "@/components/contextual/TeamPicker/listedTeams";
import { findWorkPlace } from "@/components/contextual/TeamPicker/workPlace";
import type { ChatDestination } from "../../chatPlace";

// The organization a chat goes to, the person's teams in it, and where in it
// the chat goes. Null outside a team organization, where there is nothing to
// say. `place` is null when it isn't known, or is a team the person isn't in.
export function useChatPlaces({ organizationID, teamID }: ChatDestination) {
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === organizationID && !org.isPersonal),
  );
  const teams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  if (!organization) return null;

  const ownTeams = sortTeams(
    teams.filter((team) => team.orgId === organization.id),
    listedTeamIDs ?? [],
  );
  const place =
    teamID === undefined
      ? null
      : findWorkPlace(
          { orgs: [organization], teams: ownTeams },
          organization.id,
          teamID,
        );
  return { organizationName: organization.name, teams: ownTeams, place };
}
