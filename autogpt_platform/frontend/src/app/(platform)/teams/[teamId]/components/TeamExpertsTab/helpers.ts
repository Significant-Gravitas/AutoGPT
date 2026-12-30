import { firstName, personName } from "../../../people";
import { isLongTeamName, teamInSentence } from "../../../helpers";

const NAMES = new Intl.ListFormat("en-GB", { type: "conjunction" });

export function expertsHeading(teamName: string) {
  return isLongTeamName(teamName)
    ? "The team's experts"
    : `${teamName}'s experts`;
}

export function whoUsesThem(teamName: string, canChat: boolean) {
  const team = teamInSentence(teamName, "the team");
  return canChat
    ? `Everyone in ${team} can use these, with ${team}'s connections`
    : `Everyone in ${team} sees these. They work with ${team}'s connections.`;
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
