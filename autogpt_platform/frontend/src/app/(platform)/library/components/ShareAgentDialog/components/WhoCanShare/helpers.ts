import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { Team } from "@/services/org-team/store";

export interface Sharer {
  userId: string;
  name: string;
  /** Why they can: their role, and that they made it. */
  why: string;
}

/** Who may share a team's workflow, as the server decides it: the team's
 *  admins, and the organization's owner and admins who are in the team.
 *  Having made it is no reason by itself. */
export function whoCanShare(args: {
  team: Team;
  teamMembers: TeamMemberResponse[];
  orgMembers: OrgMemberResponse[];
  makerId: string | null;
  organizationName: string;
}): Sharer[] {
  const { team, teamMembers, orgMembers, makerId, organizationName } = args;
  const admins: Sharer[] = [];
  const others: Sharer[] = [];
  for (const member of teamMembers) {
    const inOrg = orgMembers.find(({ user_id }) => user_id === member.user_id);
    const orgRole = inOrg?.is_owner
      ? `Owner of ${organizationName}, in ${team.name}`
      : inOrg?.is_admin
        ? `Admin of ${organizationName}, in ${team.name}`
        : null;
    // General's admins are the organization's owner and admins.
    const isTeamAdmin = member.is_admin && !(team.isDefault && orgRole);
    const role = isTeamAdmin ? `Team admin of ${team.name}` : orgRole;
    if (!role) continue;
    (isTeamAdmin ? admins : others).push({
      userId: member.user_id,
      name: member.name?.trim() || member.email,
      why: member.user_id === makerId ? `${role} · made this workflow` : role,
    });
  }
  return [...admins, ...others];
}

/** "Lee can share this", "Lee or Nicholas can share this", "Lee, Nicholas or
 *  2 others can share this". */
export function headline(sharers: Sharer[]) {
  const firstNames = sharers.map(({ name }) => name.split(/\s+/)[0]);
  const names = sharers.map(({ name }, i) =>
    firstNames.indexOf(firstNames[i]) === firstNames.lastIndexOf(firstNames[i])
      ? firstNames[i]
      : name,
  );
  if (names.length <= 2) return `${names.join(" or ")} can share this`;
  const more = names.length - 2;
  return `${names[0]}, ${names[1]} or ${more} ${more === 1 ? "other" : "others"} can share this`;
}
