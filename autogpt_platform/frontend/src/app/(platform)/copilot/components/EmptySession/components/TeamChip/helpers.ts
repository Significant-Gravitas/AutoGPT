import type { Org, Team } from "@/services/org-team/store";

/** Somewhere a new chat can start: a team, or the organization with no team. */
export interface ChatPlace {
  /** Null is the organization's home. */
  teamID: string | null;
  name: string;
  kind: "organization" | "general" | "private" | "open";
}

/** Everywhere in an organization a chat can start, one of them selected. */
export interface ChatPlaces {
  organization: ChatPlace;
  teams: ChatPlace[];
  selected: ChatPlace;
}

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
  };
  const places = sortTeams(
    teams.filter((team) => team.orgId === organization.id),
    listedTeamIDs ?? [],
  ).map(toPlace);
  return { organization: home, teams: places };
}

// General, the sidebar's teams in its order, then the rest by name.
function sortTeams(teams: Team[], listedTeamIDs: string[]) {
  function rank(team: Team) {
    if (team.isDefault) return -1;
    const index = listedTeamIDs.indexOf(team.id);
    return index === -1 ? listedTeamIDs.length : index;
  }
  return [...teams].sort(
    (a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name),
  );
}

function toPlace(team: Team): ChatPlace {
  return {
    teamID: team.id,
    name: team.name,
    kind: team.isDefault
      ? "general"
      : team.joinPolicy === "PRIVATE"
        ? "private"
        : "open",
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
  switch (place.kind) {
    case "organization":
      return `No team. For all of ${organizationName}.`;
    case "general":
      return `The team everyone at ${organizationName} is in`;
    case "private":
      return "Private team. Owners and admins can look.";
    case "open":
      return null;
  }
}
