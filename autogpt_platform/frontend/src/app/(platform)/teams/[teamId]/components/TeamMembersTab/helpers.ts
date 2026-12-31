import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";

import { formatDay } from "../../../helpers";
import { firstName, joinNames, personName } from "../../../people";

/** Past this many members a search takes the count's place. */
export const SEARCH_FROM = 11;
export const ROWS_SHOWN = 20;
export const GENERAL_ROWS_SHOWN = 5;

const MINUTE = 60_000;
// The most between a team being made and its maker being in it.
const MAKING = 1_000;
const DAY_MINUTES = 24 * 60;

/** You first, then the team admins, then by name. */
export function sortMembers(
  members: TeamMemberResponse[],
  userID: string | null,
) {
  return [...members].sort(
    (a, b) =>
      Number(b.user_id === userID) - Number(a.user_id === userID) ||
      Number(b.is_admin) - Number(a.is_admin) ||
      personName(a).localeCompare(personName(b)),
  );
}

interface MemberLine {
  member: TeamMemberResponse;
  isYou: boolean;
  // The team as a sentence names it.
  teamName: string;
  // The organization's name, on its owner's line.
  ownerOf: string | null;
  // The team was made in the last minutes.
  isNewTeam: boolean;
  // They were in it first, so they made it.
  isMaker: boolean;
  now: number;
}

/** Who made the team: the server puts them in it as it makes it. Null once
 *  they have left. */
export function findMaker(members: TeamMemberResponse[], createdAt: Date) {
  const [first] = [...members].sort(
    (a, b) => new Date(a.joined_at).getTime() - new Date(b.joined_at).getTime(),
  );
  if (!first) return null;
  const wait =
    new Date(first.joined_at).getTime() - new Date(createdAt).getTime();
  return wait < MAKING ? first.user_id : null;
}

/** Whether a team was made just now. `now` is up to a minute behind; further
 *  behind than that, the computer's clock is wrong and can't tell. */
export function isJustMade(createdAt: Date, now: number) {
  const age = now - new Date(createdAt).getTime();
  return age > -MINUTE && age < 2 * MINUTE;
}

/** The grey line under a member's name. */
export function describeMember({
  member,
  isYou,
  teamName,
  ownerOf,
  isNewTeam,
  isMaker,
  now,
}: MemberLine) {
  const owner = ownerOf && !isYou ? `owner of ${ownerOf}` : null;
  if (isNewTeam) {
    const line = isMaker ? "made it just now" : "added just now";
    return [
      member.is_admin
        ? `Team admin · ${line}`
        : line[0].toUpperCase() + line.slice(1),
      owner,
    ]
      .filter(Boolean)
      .join(" · ");
  }
  const day = formatDay(member.joined_at, now);
  if (isYou) {
    return `${member.is_admin ? "Team admin" : "Member"} · in ${teamName} since ${day}`;
  }
  return [member.is_admin ? `Team admin · since ${day}` : `Since ${day}`, owner]
    .filter(Boolean)
    .join(" · ");
}

/** Whom a member asks for a change: up to two of the team's admins, or the
 *  organization's when the team has none. */
export function whomToAsk(members: TeamMemberResponse[], orgName: string) {
  const admins = members.filter((member) => member.is_admin).map(firstName);
  if (!admins.length) return `${orgName}'s owner or an admin`;
  return admins.length === 1 || admins.length === 2
    ? joinNames(admins, "or")
    : "a team admin";
}

export function describeInvitation(
  invitation: InvitationResponse,
  teamName: string,
  now: number,
) {
  // Whole minutes, as `now` is up to one behind: a new one has 7 days, not 8.
  const minutes = Math.floor(
    (new Date(invitation.expires_at).getTime() - now) / MINUTE,
  );
  const left = Math.max(1, Math.ceil(minutes / DAY_MINUTES));
  const days = `${left} ${left === 1 ? "day" : "days"}`;
  return `${invitation.email} is invited, with ${days} left. They join ${teamName} when they accept.`;
}

export function orgRole(member: OrgMemberResponse) {
  if (member.is_owner) return "Owner";
  if (member.is_admin) {
    return member.is_billing_manager ? "Admin & billing" : "Admin";
  }
  return member.is_billing_manager ? "Billing manager" : "Member";
}

const ORG_ROLE_ORDER = [
  "Owner",
  "Admin",
  "Admin & billing",
  "Billing manager",
  "Member",
];

/** You first, then by what each does for the organization, then by name. */
export function sortByOrgRole(
  members: OrgMemberResponse[],
  userID: string | null,
) {
  return [...members].sort(
    (a, b) =>
      Number(b.user_id === userID) - Number(a.user_id === userID) ||
      ORG_ROLE_ORDER.indexOf(orgRole(a)) - ORG_ROLE_ORDER.indexOf(orgRole(b)) ||
      personName(a).localeCompare(personName(b)),
  );
}
