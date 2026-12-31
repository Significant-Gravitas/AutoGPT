import {
  formatTeamSize,
  isPrivateTeam,
} from "@/components/molecules/TeamRow/helpers";
import type { Org, Team } from "@/services/org-team/store";
import { sortTeams } from "@/services/org-team/team-order";
import type { ChatPlace, ChatPlaces } from "../../chatPlace";

/** More teams than this get a search field and a shorter first list. */
const MOST_TEAMS_LISTED = 7;
const FIRST_TEAMS_LISTED = 5;

export function getChatPlaces(
  organization: Org,
  teams: Team[],
  listedTeamIDs: string[] | null,
): Omit<ChatPlaces, "selected"> {
  const home: ChatPlace = {
    teamID: null,
    name: organization.name,
    kind: "organization",
    team: null,
  };
  const places = sortTeams(
    teams.filter((team) => team.orgId === organization.id),
    listedTeamIDs ?? [],
  ).map(toPlace);
  return { organization: home, teams: places };
}

function toPlace(team: Team): ChatPlace {
  return {
    teamID: team.id,
    name: team.name,
    kind: team.isDefault ? "general" : isPrivateTeam(team) ? "private" : "open",
    team,
  };
}

export function hasManyTeams(teams: ChatPlace[]) {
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
    (team, index) =>
      index < FIRST_TEAMS_LISTED || team.teamID === selected.teamID,
  );
}

function toSearchText(text: string) {
  return text.normalize("NFKC").trim().toLocaleLowerCase();
}

export function getPlaceDetail(place: ChatPlace, organizationName: string) {
  return place.team
    ? formatTeamSize(place.team, organizationName)
    : `No team. For all of ${organizationName}.`;
}
