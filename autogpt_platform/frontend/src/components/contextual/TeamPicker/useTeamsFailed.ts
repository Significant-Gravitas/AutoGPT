import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

// Whether the open organization's teams could not be loaded. Every member of
// a team organization is in its default team, so one that has loaded with no
// teams means their request failed.
export function useTeamsFailed() {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const hasNoTeams = useOrgTeamStore(
    (state) =>
      state.isLoaded &&
      isTeamOrgActive(state) &&
      !state.teams.some((team) => team.orgId === state.activeOrgID),
  );
  return enabled && hasNoTeams;
}
