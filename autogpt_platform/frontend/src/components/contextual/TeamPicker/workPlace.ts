import {
  useOrgTeamStore,
  type Org,
  type Team,
} from "@/services/org-team/store";

/** Where new work goes: a team, or an organization's own place. */
export interface WorkPlace {
  name: string;
  /** Null is the organization's own place. */
  team: Team | null;
  /** The organization's own place, where only its owner and admins may change
   *  the workflows. */
  isKeptByAdmins: boolean;
}

/** The place in a company, or null where there is nothing to name: in a
 *  person's own organization, and for a team the person isn't in. */
export function findWorkPlace(
  { orgs, teams }: { orgs: Org[]; teams: Team[] },
  organizationId: string | null,
  teamId: string | null,
): WorkPlace | null {
  const org = orgs.find(({ id }) => id === organizationId);
  if (!org || org.isPersonal) return null;
  if (teamId === null) {
    return {
      name: org.name,
      team: null,
      isKeptByAdmins: org.companyWorkflowManagers !== "MEMBERS",
    };
  }
  const team = teams.find(({ id }) => id === teamId);
  return team ? { name: team.name, team, isKeptByAdmins: false } : null;
}

/** The place something the server just made belongs to, read once. */
export function getWorkPlace(made: {
  organization_id?: string | null;
  team_id?: string | null;
}) {
  return findWorkPlace(
    useOrgTeamStore.getState(),
    made.organization_id ?? null,
    made.team_id ?? null,
  );
}
