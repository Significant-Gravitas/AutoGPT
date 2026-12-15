import type { Team } from "./store";

/** How many of the person's teams the sidebar lists after General. */
const LISTED_TEAM_COUNT = 4;

/**
 * The teams the sidebar lists after General. When the team list arrives
 * (nothing listed before), the ones used most recently. After that the order
 * holds for the visit: a team the person left drops out, and the most
 * recently used of the rest fills its place. An empty list is one still
 * loading, so nothing is listed yet.
 */
export function listTeams(
  listedBefore: string[] | null,
  teams: Team[],
): string[] | null {
  if (teams.length === 0) return null;
  const others = teams.filter((team) => !team.isDefault);
  const kept = (listedBefore ?? []).filter((id) =>
    others.some((team) => team.id === id),
  );
  const rest = others
    .filter((team) => !kept.includes(team.id))
    .sort(byLastUsed)
    .map((team) => team.id);
  return [...kept, ...rest].slice(0, LISTED_TEAM_COUNT);
}

/**
 * A team the person opened that isn't listed goes first, right after General,
 * and the last one listed drops out. A listed team stays where it is.
 */
export function listOpenedTeam(listed: string[], team: Team): string[] {
  if (team.isDefault || listed.includes(team.id)) return listed;
  return [team.id, ...listed].slice(0, LISTED_TEAM_COUNT);
}

/** Whether the store has `team` as the person's most recently used. */
export function isNewestTeam(team: Team, teams: Team[]) {
  if (team.lastUsedAt === null || team.lastUsedAt === undefined) return false;
  const usedAt = team.lastUsedAt;
  return teams.every(
    (other) => other.id === team.id || usedTime(other) < usedAt,
  );
}

// Newest first. A team with no time goes last, then by name.
function byLastUsed(a: Team, b: Team) {
  return usedTime(b) - usedTime(a) || a.name.localeCompare(b.name);
}

function usedTime(team: Team) {
  return team.lastUsedAt ?? Number.NEGATIVE_INFINITY;
}
