import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import {
  flagsToRole,
  roleLabel,
  type OrgRole,
} from "../OrgRoleSelect/roleAccess";

interface Viewer {
  isSelf: boolean;
  isAdmin: boolean;
  isOwner: boolean;
}

// What the viewer may do to a member. Only the owner hands out or takes away
// admin and billing manager, or removes someone who holds one (the backend's
// orgs/roles.py); admins remove plain members.
export function memberActions(
  member: OrgMemberResponse,
  { isSelf, isAdmin, isOwner }: Viewer,
) {
  const isManaged = isAdmin && !member.is_owner && !isSelf;
  return {
    canRemove: isManaged && (isOwner || flagsToRole(member) === "member"),
    canChangeRole: isManaged && isOwner,
  };
}

export function personName(member: OrgMemberResponse) {
  return member.name?.trim() || member.email;
}

export function firstName(member: OrgMemberResponse) {
  return personName(member).split(/\s+/)[0];
}

export function memberRoleLabel(member: OrgMemberResponse) {
  return member.is_owner ? "Owner" : roleLabel(flagsToRole(member));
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
  return !isExpired(invitation) && daysUntil(invitation.expires_at) <= 1;
}

export function timeLeft(invitation: InvitationResponse) {
  if (isExpired(invitation))
    return `Expired ${formatDay(invitation.expires_at)}`;
  const days = daysUntil(invitation.expires_at);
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
// the organization's teams aren't known.
export function invitedTeamNames(
  invitation: InvitationResponse,
  teams: TeamResponse[],
) {
  const general = teams.find((team) => team.is_default);
  const named = invitation.team_ids
    .map((id) => teams.find((team) => team.id === id))
    .filter((team) => team !== undefined && !team.is_default);
  return [general, ...named].flatMap((team) => (team ? [team.name] : []));
}

export function invitedLine(
  invitation: InvitationResponse,
  teams: TeamResponse[],
) {
  const isToday = daysUntil(invitation.created_at) === 0;
  const invited = isToday
    ? "Invited today"
    : `Invited ${formatDay(invitation.created_at)}`;
  const names = invitedTeamNames(invitation, teams);
  return names.length > 0 ? `${invited}, to join ${joinNames(names)}` : invited;
}

export function matchesSearch(
  search: string,
  ...texts: (string | null | undefined)[]
) {
  const wanted = search.trim().toLowerCase();
  return texts.some((text) => text?.toLowerCase().includes(wanted));
}
