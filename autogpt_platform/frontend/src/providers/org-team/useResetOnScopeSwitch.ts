"use client";

import { resetScopedQueries } from "@/services/org-team/scoped-queries";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect, useRef } from "react";

/**
 * Drops organization-scoped data when the scope changes under it. Never on the
 * first load: until a workspace is open nothing was scoped, and requests sent
 * meanwhile went out as the personal workspace, which the provider refetches
 * itself if another one opens. A team change counts only once its workspace
 * had loaded; an organization change always counts, so a second switch that
 * lands before the first loaded still drops what went out under the first.
 *
 * Then the organization is open: the page's requests wait for that, so none
 * goes out before the reset only to be dropped and sent again.
 */
export function useResetOnScopeSwitch() {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const previous = useRef({
    orgID: activeOrgID,
    teamID: activeTeamID,
    loaded: isLoaded,
  });

  useEffect(() => {
    const before = previous.current;
    previous.current = {
      orgID: activeOrgID,
      teamID: activeTeamID,
      loaded: isLoaded,
    };
    if (before.orgID !== null) {
      const orgChanged = before.orgID !== activeOrgID;
      const teamChanged = before.teamID !== activeTeamID;
      if (orgChanged || (teamChanged && before.loaded)) resetScopedQueries();
    }
    if (activeOrgID) useOrgTeamStore.getState().setOrgOpen(activeOrgID);
  }, [activeOrgID, activeTeamID, isLoaded]);
}
