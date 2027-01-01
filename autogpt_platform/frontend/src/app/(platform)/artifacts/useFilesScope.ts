import { useSearchParams } from "next/navigation";

import { isWorkspaceOpen, useOrgTeamStore } from "@/services/org-team/store";

/** In the address: the one team whose files the page is open on. */
export const FILES_TEAM_PARAM = "teamId";
// In its place: every file, whichever team is open in the app.
export const EVERY_TEAM = "all";

/**
 * Whose files the page lists and adds to: those of the team the address names,
 * if the person is in it, every team's if it says so, else those of the
 * workspace open in the app. Waits for the person's teams before it answers
 * for a team.
 */
export function useFilesScope() {
  const organizationId = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const teams = useOrgTeamStore((state) => state.teams);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const isOpen = useOrgTeamStore(isWorkspaceOpen);
  const asked = useSearchParams().get(FILES_TEAM_PARAM);
  const team = teams.find((each) => each.id === asked) ?? null;

  return {
    organizationId,
    teamId: asked === EVERY_TEAM ? null : (team?.id ?? activeTeamID),
    // The team the address names, null without one.
    team,
    // The address asks for every team's.
    isEveryTeam: asked === EVERY_TEAM,
    isReady: asked && asked !== EVERY_TEAM ? isLoaded : isOpen,
  };
}
