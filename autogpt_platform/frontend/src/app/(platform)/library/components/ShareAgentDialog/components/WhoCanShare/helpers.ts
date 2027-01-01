import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { Team } from "@/services/org-team/store";

export interface Sharer {
  userId: string;
  /** Their name, or their email when they gave none. */
  name: string;
  /** What a sentence calls them. */
  firstName: string;
  email: string;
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
  const byUserId = new Map(orgMembers.map((each) => [each.user_id, each]));
  for (const member of teamMembers) {
    const inOrg = byUserId.get(member.user_id);
    // Being removed from the organization, they can be in the team a while
    // longer, but no longer share.
    if (!inOrg) continue;
    const orgRole = inOrg.is_owner
      ? `Owner of ${organizationName}, in ${team.name}`
      : inOrg.is_admin
        ? `Admin of ${organizationName}, in ${team.name}`
        : null;
    // General's admins are the organization's owner and admins.
    const isTeamAdmin = member.is_admin && !(team.isDefault && orgRole);
    const role = isTeamAdmin ? `Team admin of ${team.name}` : orgRole;
    if (!role) continue;
    const name = member.name?.trim();
    (isTeamAdmin ? admins : others).push({
      userId: member.user_id,
      name: name || member.email,
      firstName: name ? name.split(/\s+/)[0] : member.email.split("@")[0],
      email: member.email,
      why: member.user_id === makerId ? `${role} · made this workflow` : role,
    });
  }
  const sharers = [...admins, ...others];
  const isAlone = isTheOnlyOne(sharers.map(({ name }) => name));
  return sharers.map((sharer) =>
    isAlone(sharer.name)
      ? sharer
      : { ...sharer, why: `${sharer.email} · ${sharer.why}` },
  );
}

function isTheOnlyOne(names: string[]) {
  return (name: string) => names.indexOf(name) === names.lastIndexOf(name);
}

/** "Lee can share this", "Lee or Nicholas can share this", "Lee, Nicholas or
 *  2 others can share this". */
export function headline(sharers: Sharer[]) {
  const isFirstNameAlone = isTheOnlyOne(sharers.map((each) => each.firstName));
  const isNameAlone = isTheOnlyOne(sharers.map((each) => each.name));
  const names = sharers.map(({ firstName, name, email }) => {
    if (isFirstNameAlone(firstName)) return firstName;
    return isNameAlone(name) ? name : email;
  });
  if (names.length <= 2) return `${names.join(" or ")} can share this`;
  const more = names.length - 2;
  return `${names[0]}, ${names[1]} or ${more} ${more === 1 ? "other" : "others"} can share this`;
}
