import { isLongTeamName } from "../../../helpers";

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
