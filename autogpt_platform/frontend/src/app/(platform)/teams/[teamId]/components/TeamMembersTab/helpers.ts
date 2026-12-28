import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";

export function memberLabel(member: TeamMemberResponse) {
  return member.name?.trim() || member.email;
}

/** Admins first, then by name. */
export function sortMembers(members: TeamMemberResponse[]) {
  return [...members].sort(
    (a, b) =>
      Number(b.is_admin) - Number(a.is_admin) ||
      memberLabel(a).localeCompare(memberLabel(b)),
  );
}
