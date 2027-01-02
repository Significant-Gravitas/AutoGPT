import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

import { formatWorkflows, generalPurpose } from "../helpers";

export const TEAM_TABS = ["chats", "experts", "workflows", "members"] as const;
export type TeamTab = (typeof TEAM_TABS)[number];

export function isTeamTab(value: string): value is TeamTab {
  return (TEAM_TABS as readonly string[]).includes(value);
}

/** The server hides a team the person may not see: a private one they aren't
 *  in, or one that is gone. */
export function isTeamUnavailable(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}

/** An organization's answer that the team isn't there for this person: hidden
 *  or gone, or they are no longer in the organization themselves. */
export function isTeamNotThere(error: unknown) {
  return (
    isTeamUnavailable(error) ||
    (error instanceof ApiError && error.status === 403)
  );
}

/** Under the team's name: what it is for, or null. */
export function describeTeamPlace(team: TeamResponse, orgName: string) {
  const purpose = team.description?.trim();
  if (purpose) return purpose;
  return team.is_default ? generalPurpose(orgName) : null;
}

/** In its place for someone looking in at a private team, who isn't told what
 *  it is for: how much is in it. */
export function countTeamPlace(team: TeamResponse) {
  return [
    "Private team",
    countMembers(team.member_count),
    formatWorkflows(team),
  ].filter(Boolean);
}

export function countMembers(count: number) {
  return `${count} ${count === 1 ? "member" : "members"}`;
}

const MOST_LETTERS_ON_A_BUTTON = 28;

/** The button from another place to a team of the organization. */
export function switchAndOpenLabel(orgName: string, teamName: string) {
  const letters = [...orgName].length + [...teamName].length;
  return letters > MOST_LETTERS_ON_A_BUTTON
    ? "Switch and open it"
    : `Switch to ${orgName} and open ${teamName}`;
}
