import { isLongTeamName, teamInSentence } from "../../../helpers";

export const NAMES = new Intl.ListFormat("en-GB", { type: "conjunction" });

export function expertsHeading(teamName: string) {
  return isLongTeamName(teamName)
    ? "The team's experts"
    : `${teamName}'s experts`;
}

export const CONNECTIONS_ID = "team-connections";

export function connectionsHeading(teamName: string) {
  return isLongTeamName(teamName)
    ? "The team's connections"
    : `${teamName}'s connections`;
}

/** "Design's team admins, and Acme's owner and admins in this team": they
 *  "can connect one". */
export function whoConnects(teamName: string, orgName: string) {
  return `${teamInSentence(teamName, "The team")}'s team admins, and ${orgName}'s owner and admins in this team`;
}
