import { normalizeTeam, type TeamFields } from "./normalize";
import { useOrgTeamStore } from "./store";

interface MemberTeamFields extends TeamFields {
  is_member: boolean;
}

// The store lists the active organization's teams the person belongs to, and
// the create pickers read it. Refresh it from a freshly loaded team list after
// anything that can change those memberships (joining, leaving, adding a
// member, creating a team), so the pickers follow without a page load.
export function syncMemberTeams(orgId: string, teams: MemberTeamFields[]) {
  const { activeOrgID, activeTeamID, setTeams, setActiveTeam } =
    useOrgTeamStore.getState();
  if (orgId !== activeOrgID) return;
  const memberTeams = teams.filter((team) => team.is_member);
  setTeams(memberTeams.map(normalizeTeam));
  if (activeTeamID && !memberTeams.some((team) => team.id === activeTeamID)) {
    setActiveTeam(null);
  }
}
