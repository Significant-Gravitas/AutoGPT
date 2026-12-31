"use client";

import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect } from "react";
import { fetchTeams, shareTeamList } from "./workspace-lookup";

interface Args {
  // Organizations are on and the user is known: only then is the active
  // organization one the user picked, with teams to list.
  enabled: boolean;
}

/**
 * Loads the active organization's teams the user belongs to, for the team
 * filters, and marks the workspace loaded. A saved team the user has left is
 * dropped. Without organizations the provider loads the one default team
 * itself.
 */
export function useMemberTeams({ enabled }: Args) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const teamRetries = useOrgTeamStore((state) => state.teamRetries);

  useEffect(() => {
    if (!enabled || !activeOrgID) return;

    let cancelled = false;
    const store = useOrgTeamStore.getState();
    store.setTeams([]);
    store.setLoaded(false);
    const askedAt = Date.now();

    void fetchTeams(activeOrgID).then((teams) => {
      if (cancelled) return;
      // Teams in the store by now came from a screen that changed them since
      // (joined one, say): that list is newer than this answer.
      const hasNewerTeams = useOrgTeamStore.getState().teams.length > 0;
      if (teams.ok && !hasNewerTeams) {
        syncMemberTeams(
          activeOrgID,
          shareTeamList(activeOrgID, teams.value, askedAt),
        );
      }
      useOrgTeamStore.getState().setLoaded(true);
    });

    return () => {
      cancelled = true;
    };
  }, [enabled, activeOrgID, teamRetries]);
}
