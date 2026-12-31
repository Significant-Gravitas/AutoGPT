import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import { daysStillOpen } from "@/services/org-team/invitation-words";

import { flagsToRole, roleLabel, type OrgRole } from "../../roleAccess";

export function personName(member: OrgMemberResponse) {
  return member.name?.trim() || member.email;
}

export const MEMBERS_SECTION_ID = "org-members";

export function memberRowId(member: OrgMemberResponse) {
  return `org-member-${member.user_id}`;
}

export function firstName(member: OrgMemberResponse) {
  return personName(member).split(/\s+/)[0];
}

const LONGEST_NAME_SAID = 24;

// How a button, and what stands under a title with the full name, speaks of
// somebody: by their first name, or as "they" where that is a long address.
export function wordsFor(member: OrgMemberResponse, name = firstName(member)) {
  if (name.length > LONGEST_NAME_SAID)
    return {
      They: "They",
      they: "they",
      them: "them",
      Their: "Their",
      their: "their",
      theirs: "theirs",
      verb: (_: string, plural: string) => plural,
    };
  return {
    They: name,
    they: name,
    them: name,
    Their: `${name}'s`,
    their: `${name}'s`,
    theirs: `${name}'s`,
    verb: (singular: string) => singular,
  };
}

export function memberRoleLabel(member: OrgMemberResponse) {
  return member.is_owner ? "Owner" : roleLabel(flagsToRole(member));
}

// The line of a removal's list about the invitations somebody sent. Only for
// those who have some, and for everybody while that isn't known: whoever sent
// them can have another role by now.
export function sentInvitationsLine(
  sender: OrgMemberResponse,
  they: string,
  waiting: InvitationResponse[] | null,
) {
  if (!waiting) return `Any invitations ${they} sent that nobody has accepted`;
  return waiting.some(
    (invitation) => invitation.invited_by_user_id === sender.user_id,
  )
    ? `Invitations ${they} sent that nobody has accepted`
    : null;
}

const ROLE_ORDER: OrgRole[] = [
  "admin_billing",
  "admin",
  "billing_manager",
  "member",
];

function roleRank(member: OrgMemberResponse) {
  return member.is_owner ? -1 : ROLE_ORDER.indexOf(flagsToRole(member));
}

export function sortMembers(members: OrgMemberResponse[]) {
  return [...members].sort(
    (a, b) =>
      roleRank(a) - roleRank(b) || personName(a).localeCompare(personName(b)),
  );
}

export function membersHeading(memberCount: number, invitedCount: number) {
  const people = memberCount === 1 ? "1 member" : `${memberCount} members`;
  return invitedCount > 0 ? `${people}, ${invitedCount} invited` : people;
}

const NAMES = new Intl.ListFormat("en-GB", { type: "conjunction" });

export function joinNames(names: string[]) {
  return NAMES.format(names);
}

const EITHER = new Intl.ListFormat("en-GB", { type: "disjunction" });

export function anyOfNames(names: string[]) {
  return EITHER.format(names);
}

// "Mar 3, 2026"
export function formatDate(date: Date | string) {
  return new Date(date).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

// "Thu, Dec 17"
export function formatDay(date: Date | string) {
  return new Date(date).toLocaleDateString("en-US", {
    weekday: "short",
    month: "short",
    day: "numeric",
  });
}

// Calendar days from now until then, in the reader's time zone.
export function daysUntil(date: Date | string, now = new Date()) {
  const then = new Date(date);
  const from = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  const to = Date.UTC(then.getFullYear(), then.getMonth(), then.getDate());
  return Math.round((to - from) / 86_400_000);
}

export function isExpired(invitation: InvitationResponse, now = new Date()) {
  return new Date(invitation.expires_at) <= now;
}

export function endsSoon(invitation: InvitationResponse) {
  return !isExpired(invitation) && daysStillOpen(invitation.expires_at) <= 1;
}

export function timeLeft(invitation: InvitationResponse) {
  if (isExpired(invitation))
    return `Expired ${formatDay(invitation.expires_at)}`;
  const days = daysStillOpen(invitation.expires_at);
  if (days <= 0) return "Ends today";
  if (days === 1) return "Ends tomorrow";
  return `${days} days left`;
}

function byExpiry(a: InvitationResponse, b: InvitationResponse) {
  return new Date(a.expires_at).getTime() - new Date(b.expires_at).getTime();
}

// Who is still invited, the one that ends soonest first, and whose invitation
// ran out, the latest first.
export function splitInvitations(invitations: InvitationResponse[]) {
  return {
    waiting: invitations.filter((row) => !isExpired(row)).sort(byExpiry),
    expired: invitations
      .filter((row) => isExpired(row))
      .sort((a, b) => byExpiry(b, a)),
  };
}

// The teams an invitation leads to: General, which everyone joins, then those
// it names. One deleted since is left out, as joining skips it. Empty while
// the organization's teams aren't known, and where one of them may be a
// private team the viewer isn't told about.
export function invitedTeamNames(
  invitation: InvitationResponse,
  teams: TeamResponse[],
  seesEveryTeam: boolean,
) {
  const isKnown = invitation.team_ids.every((id) =>
    teams.some((team) => team.id === id),
  );
  if (!isKnown && !seesEveryTeam) return [];
  const general = teams.find((team) => team.is_default);
  const named = invitation.team_ids
    .map((id) => teams.find((team) => team.id === id))
    .filter((team) => team !== undefined && !team.is_default);
  return [general, ...named].flatMap((team) => (team ? [team.name] : []));
}

export function invitedLine(
  invitation: InvitationResponse,
  teamNames: string[],
) {
  const isToday = daysUntil(invitation.created_at) === 0;
  const invited = isToday
    ? "Invited today"
    : `Invited ${formatDay(invitation.created_at)}`;
  return teamNames.length > 0
    ? `${invited}, to join ${joinNames(teamNames)}`
    : invited;
}

export function matchesSearch(
  search: string,
  ...texts: (string | null | undefined)[]
) {
  const wanted = search.trim().toLowerCase();
  return texts.some((text) => text?.toLowerCase().includes(wanted));
}
