import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

export const INVITATION_PARAM = "invitation";
export const ANY_INVITATION = "waiting";

/**
 * Home with an invitation's sheet open: the one with this id or, without one,
 * whatever waits, a list when there are several.
 */
export function getInvitationHref(invitationId?: string) {
  return `/home?${INVITATION_PARAM}=${encodeURIComponent(invitationId ?? ANY_INVITATION)}`;
}

const LISTED_TEAMS = 4;

/** The person's own teams, General first, and how many aren't listed. */
export function toWelcomeTeams(teams: TeamResponse[]) {
  const own = teams
    .filter((team) => team.is_member)
    .toSorted((a, b) => Number(b.is_default) - Number(a.is_default));
  return {
    count: own.length,
    listed: own.slice(0, LISTED_TEAMS),
    more: Math.max(0, own.length - LISTED_TEAMS),
    first: own.find((team) => !team.is_default) ?? null,
  };
}

/** A team's size, as its row says it. */
export function describeTeamSize(team: TeamResponse) {
  const members = `${team.member_count} ${team.member_count === 1 ? "member" : "members"}`;
  if (team.is_default) return `Everyone · ${members}`;
  if (team.join_policy === "PRIVATE") return `Private · ${members}`;
  return members;
}

const FACES = 4;
const NAMED_PEOPLE = 3;

/**
 * Who is there besides the person, in one line: whoever invited them first,
 * where that is known, then the owner.
 */
export function toWelcomePeople(
  members: OrgMemberResponse[],
  userId: string | undefined,
  invitedBy: string | null,
) {
  function rank(member: OrgMemberResponse) {
    if (invitedBy && (member.name || member.email) === invitedBy) return 0;
    return member.is_owner ? 1 : 2;
  }
  const others = members
    .filter((member) => member.user_id !== userId)
    .toSorted((a, b) => rank(a) - rank(b));
  const self = members.filter((member) => member.user_id === userId);
  const faces =
    others.length > 1 ? others.slice(0, FACES) : [...others, ...self];
  return {
    count: members.length,
    faces: faces.map((member) => ({
      id: member.id,
      name: member.name || member.email,
    })),
    line: describePeople(others.map(toFirstName)),
  };
}

function describePeople(names: string[]) {
  if (names.length === 0) return "Just you so far";
  if (names.length === 1) return `Just you and ${names[0]} so far`;
  const rest = names.length - NAMED_PEOPLE;
  if (rest <= 0) return `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
  const named = names.slice(0, NAMED_PEOPLE).join(", ");
  return `${named} and ${rest} ${rest === 1 ? "other" : "others"}`;
}

function toFirstName(member: OrgMemberResponse) {
  return member.name?.trim().split(/\s+/)[0] || member.email;
}
