/** Where a team's experts are: its page, which has no tab of its own for them
 *  yet. */
export function getTeamExpertsHref(teamID: string) {
  return `/teams/${teamID}`;
}

/** The page of one of a team's experts. From the team's own page it leads back
 *  there, else to Experts. */
export function getTeamExpertHref(
  expert: { id: string; team_id: string },
  from?: "team",
) {
  const page = `/teams/${expert.team_id}/experts/${expert.id}`;
  return from ? `${page}?from=${from}` : page;
}
