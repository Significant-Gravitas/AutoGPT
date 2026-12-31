import type { Team } from "@/services/org-team/store";
import type { ChatPlaces } from "../../chatPlace";

/** More teams than this get a search field and a shorter first list. */
const MOST_TEAMS_LISTED = 7;
const FIRST_TEAMS_LISTED = 5;

export function hasManyTeams(teams: Team[]) {
  return teams.length > MOST_TEAMS_LISTED;
}

/** The team rows on screen. The picked team is always among the first ones. */
export function getVisibleTeams(
  { teams, selected }: ChatPlaces,
  query: string,
  showsAll: boolean,
) {
  const wanted = toSearchText(query);
  if (wanted) {
    return teams.filter((team) => toSearchText(team.name).includes(wanted));
  }
  if (showsAll || !hasManyTeams(teams)) return teams;
  return teams.filter(
    (team, index) => index < FIRST_TEAMS_LISTED || team.id === selected.id,
  );
}

function toSearchText(text: string) {
  return text.normalize("NFKC").trim().toLocaleLowerCase();
}
