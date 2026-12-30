import type { Team } from "@/services/org-team/store";

export const ALL_TEAMS_HREF = "/teams";
export const ALL_TEAMS_ROW = "all-teams";

/** What a screen reader says for All teams: what its count counts. */
export function getAllTeamsLabel(teamCount: number | null) {
  if (teamCount === null) return undefined;
  return `All teams, ${teamCount} ${teamCount === 1 ? "team" : "teams"}`;
}

/**
 * The sidebar's team rows: General, then the teams the store lists after it,
 * in that order. None when the person is only in General: All teams is
 * enough then.
 */
export function getTeamPlaces(teams: Team[], listedTeamIDs: string[] | null) {
  const listed = (listedTeamIDs ?? []).flatMap((id) => {
    const team = teams.find((member) => member.id === id);
    return team ? [team] : [];
  });
  if (listed.length === 0) return [];
  const general = teams.find((team) => team.isDefault);
  return general ? [general, ...listed] : listed;
}

/**
 * Which row the page lights: a listed team's own row on its place, and All
 * teams on the All teams page or on the place of a team that isn't listed,
 * such as one the person only looks at.
 */
export function getActiveTeamRow(pathname: string | null, places: Team[]) {
  if (pathname === ALL_TEAMS_HREF) return ALL_TEAMS_ROW;
  if (!pathname?.startsWith(`${ALL_TEAMS_HREF}/`)) return null;
  const teamID = decodeSegment(
    pathname.slice(ALL_TEAMS_HREF.length + 1).split("/")[0],
  );
  return places.some((team) => team.id === teamID) ? teamID : ALL_TEAMS_ROW;
}

// `getTeamHref` encodes the team's id in its place's path.
function decodeSegment(segment: string) {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}
