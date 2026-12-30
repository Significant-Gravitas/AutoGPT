import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

export const TEAM_TABS = ["chats", "workflows", "members"] as const;
export type TeamTab = (typeof TEAM_TABS)[number];

export function isTeamTab(value: string): value is TeamTab {
  return (TEAM_TABS as readonly string[]).includes(value);
}

/** The server hides a team the person may not see: a private one they aren't
 *  in, or one that is gone. */
export function isTeamUnavailable(error: unknown) {
  return error instanceof ApiError && error.status === 404;
}

/** Under the team's name: open or private, how many people, the company. */
export function describeTeamPlace(team: TeamResponse, orgName: string) {
  if (team.is_default) return `Everyone in ${orgName}`;
  const people = `${team.member_count} ${team.member_count === 1 ? "member" : "members"}`;
  const access = team.join_policy === "OPEN" ? "Open team" : "Private team";
  return [access, people, orgName].filter(Boolean).join(" · ");
}

const MOST_LETTERS_ON_A_BUTTON = 28;

/** The button from the person's own place to a team of the organization. */
export function switchAndOpenLabel(orgName: string, teamName: string) {
  const letters = [...orgName].length + [...teamName].length;
  return letters > MOST_LETTERS_ON_A_BUTTON
    ? "Switch and open it"
    : `Switch to ${orgName} and open ${teamName}`;
}
