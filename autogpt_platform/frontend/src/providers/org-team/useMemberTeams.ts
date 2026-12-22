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

  useEffect(() => {
    if (!enabled || !activeOrgID) return;

    let cancelled = false;
    const store = useOrgTeamStore.getState();
    store.setTeams([]);
    store.setLoaded(false);

    void fetchTeams(activeOrgID).then((teams) => {
      if (cancelled) return;
      if (teams.ok) {
        shareTeamList(activeOrgID, teams.value);
        syncMemberTeams(activeOrgID, teams.value);
      }
      useOrgTeamStore.getState().setLoaded(true);
    });

    return () => {
      cancelled = true;
    };
  }, [enabled, activeOrgID]);
}
