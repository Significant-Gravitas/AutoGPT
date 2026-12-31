/** The Experts page, on one of the person's teams as if they had picked it. */
export function getExpertsHref(teamID?: string) {
  return teamID ? `/experts?team=${encodeURIComponent(teamID)}` : "/experts";
}

/** Where a team's experts are: its page, which has no tab of its own for them
 *  yet. */
export function getTeamExpertsHref(teamID: string) {
  return `/teams/${teamID}`;
}

/** The page of one of a team's experts. */
export function getTeamExpertHref(expert: { id: string; team_id: string }) {
  return `/teams/${expert.team_id}/experts/${expert.id}`;
}
