import { normalizeTeam, type TeamFields } from "./normalize";
import { type Team, useOrgTeamStore } from "./store";

export interface MemberTeamFields extends TeamFields {
  is_member: boolean;
}

/** The teams in an organization's team list that the person belongs to. */
export function toMemberTeams(teams: MemberTeamFields[]): Team[] {
  return teams.filter((team) => team.is_member).map(normalizeTeam);
}

/**
 * Puts the active organization's member teams in the store, which the team
 * filters and create pickers read, and drops an active team the person has
 * left.
 */
export function setMemberTeams(orgId: string, teams: Team[]) {
  const { activeOrgID, activeTeamID, setTeams, setActiveTeam } =
    useOrgTeamStore.getState();
  if (orgId !== activeOrgID) return;
  setTeams(teams);
  if (activeTeamID && !teams.some((team) => team.id === activeTeamID)) {
    setActiveTeam(null);
  }
}

// Refresh the store from a freshly loaded team list after anything that can
// change those memberships (joining, leaving, adding a member, creating a
// team), so the pickers follow without a page load.
export function syncMemberTeams(orgId: string, teams: MemberTeamFields[]) {
  setMemberTeams(orgId, toMemberTeams(teams));
}

/** A team the person has just made or joined, ahead of the next list. */
export function addMemberTeam(orgId: string, team: TeamFields) {
  const { teams } = useOrgTeamStore.getState();
  const others = teams.filter((each) => each.id !== team.id);
  setMemberTeams(orgId, [...others, normalizeTeam(team)]);
}
