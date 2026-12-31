import { useOrgTeamStore } from "@/services/org-team/store";
import type { ChatDestination, ChatPlace } from "../../chatPlace";
import { sortTeams } from "@/services/org-team/team-order";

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
  const team = ownTeams.find((candidate) => candidate.id === teamID) ?? null;
  const place: ChatPlace | null =
    team || teamID === null
      ? { name: team?.name ?? organization.name, team }
      : null;
  return { organizationName: organization.name, teams: ownTeams, place };
}
