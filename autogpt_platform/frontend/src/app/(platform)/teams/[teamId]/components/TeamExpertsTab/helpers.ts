import { firstName, personName } from "../../../people";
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

/** "Nadia Rahman manages Design's experts." Null while nobody is known to. */
export function whoManages(
  teamName: string,
  managers: { name?: string | null; email: string }[],
) {
  if (managers.length === 0) return null;
  const experts = `${teamInSentence(teamName)}'s experts`;
  return managers.length === 1
    ? `${personName(managers[0])} manages ${experts}.`
    : `${NAMES.format(managers.map(firstName))} manage ${experts}.`;
}
